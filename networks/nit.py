import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F
import ipdb as pdb
import torchvision.models as models

# ====== 替换 nit.py 原来的 class NIT 为以下版本 ======
import torch
import torch.nn as nn
import torch.nn.functional as F

class NIT(nn.Module):
    """
    Trainer 里 self.models["nit_decoder"] 调用的模块：
    - 仍然输出 outputs_list: [scale0, scale1, scale2, scale3]，每个是 [B,2,h,w]
    - 额外返回 moe_aux_loss（用于 trainer 加到总 loss）
    """
    def __init__(self, pose_encoder, opt=None):
        super().__init__()

        # 这些参数都用 getattr 做了默认值：你不加新 flag 也能跑
        self.use_moe = True if opt is None else getattr(opt, "nit_use_moe", True)
        self.num_bins = 3 if opt is None else getattr(opt, "nit_bins", 3)
        self.patch_base = 8 if opt is None else getattr(opt, "nit_patch", 8)

        min_d = 0.1 if opt is None else getattr(opt, "min_depth", 0.1)
        max_d = 80.0 if opt is None else getattr(opt, "max_depth", 80.0)

        if self.use_moe:
            self.decoder = MoEDepthDecoder(
                num_ch_enc = [64, 64, 128, 256, 512],
                scales=[0, 1, 2, 3],
                use_skips=False,
                num_output_channels=2,
                num_bins=self.num_bins,
                patch_base=self.patch_base,
                min_depth=min_d,
                max_depth=max_d,
            )
        else:
            # 你的旧版本行为
            self.decoder = DepthDecoder(
                np.array([64, 64, 128, 256, 512]),
                [0, 1, 2, 3],
                use_skips=False,
                use_activation=False,
                num_output_channels=2
            )

    def forward(self, features, depth_pyramid=None):
        if self.use_moe:
            outputs, moe_aux = self.decoder(features, depth_pyramid=depth_pyramid)
            outputs_list = [outputs[key] for key in outputs.keys()][::-1]  # -> [0,1,2,3]
            return outputs_list, moe_aux
        else:
            outputs = self.decoder(features)
            outputs_list = [outputs[key] for key in outputs.keys()][::-1]
            moe_aux = torch.zeros((), device=outputs_list[0].device)
            return outputs_list, moe_aux


class Conv3x3(nn.Module):
    """Layer to pad and convolve input
    """
    def __init__(self, in_channels, out_channels, use_refl=True):
        super(Conv3x3, self).__init__()
        use_refl = True 
        if use_refl:
            self.pad = nn.ReflectionPad2d(1)
        else:
            self.pad = nn.ZeroPad2d(1)
        self.conv = nn.Conv2d(int(in_channels), int(out_channels), 3)

    def forward(self, x):
        out = self.pad(x)
        out = self.conv(out)
        return out


class ConvBlock(nn.Module):
    """Layer to perform a convolution followed by ELU
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.conv = Conv3x3(in_channels, out_channels)
        self.nonlin = nn.ELU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.nonlin(out)
        return out

def upsample(x):
    """Upsample input tensor by a factor of 2
    """
    return F.interpolate(x, scale_factor=2, mode="nearest")

def interpolate2d_as(inputs, target_as, mode="bilinear"):
    _, _, h, w = target_as.size()
    return F.interpolate(inputs, [h, w], mode=mode, align_corners=True)

class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True,use_activation=True):
        super(DepthDecoder, self).__init__()


        # 输出通道数（如预测 disp / mask 时为 1）
        self.num_output_channels = num_output_channels

        # 是否使用 skip connection（U-Net结构）
        self.use_skips = use_skips

        # 上采样方式（最近邻）
        self.upsample_mode = 'nearest'

        # 网络处理的多尺度列表（从高到低：原图、1/2、1/4、1/8）
        self.scales = scales # [0, 1, 2, 3]
        

        # 是否使用激活函数（如 sigmoid）
        self.use_activation = False

        # 编码器各个stage的输出通道数（通常为 ResNet18 或 ResNet50 输出）
        self.num_ch_enc = num_ch_enc # #np.array([64, 64, 128, 256, 512])
        print('num_ch_enc = ',num_ch_enc) #[40,80,128]
        # 解码器每一层的通道数（自定义的倒金字塔结构）
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])

        # decoder
        self.convs = OrderedDict()
        for i in range(4, -1, -1):
            # upconv_0
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        for s in self.scales:
            self.convs[("dispconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)

        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}

        # decoder
        x = input_features[-1]
        # print('len(input_features) = ',len(input_features))
        # print('input_features[0].shape = ',input_features[0].shape)
        # print('input_features[1].shape = ',input_features[1].shape)
        # print('input_features[2].shape = ',input_features[2].shape)
        # print('input_features[3].shape = ',input_features[3].shape)
        # print('input_features[4].shape = ',input_features[4].shape)
        '''
            len(input_features) =  5
            input_features[0].shape =  torch.Size([12, 64, 240, 240])
            input_features[1].shape =  torch.Size([12, 64, 120, 120])
            input_features[2].shape =  torch.Size([12, 128, 60, 60])
            input_features[3].shape =  torch.Size([12, 256, 30, 30])
            input_features[4].shape =  torch.Size([12, 512, 15, 15])
        '''
        
        # print('x.shape = ',x.shape)
        # pdb.set_trace()
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = [upsample(x)]
            if self.use_skips and i > 0: # nit use_skips = False 不进来
               #print(x[0].shape,input_features[i-1].shape)
                reshaped_input_feat = interpolate2d_as(input_features[i-1],x[0])
                x += [reshaped_input_feat]                    
            
            x = torch.cat(x, 1)
            x = self.convs[("upconv", i, 1)](x)
            if i in self.scales:
                if self.use_activation:
                    self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))
                else:
                    self.outputs[("disp", i)] = self.convs[("dispconv", i)](x)
                #self.outputs[("disp", i)] = self.convs[("dispconv", i)](x)

        return self.outputs





class ResNetMultiImageInput(models.ResNet):
    """Constructs a resnet model with varying number of input images.
    Adapted from https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py
    """
    def __init__(self, block, layers, num_classes=1000, num_input_images=1):
        super(ResNetMultiImageInput, self).__init__(block, layers)
        self.inplanes = 64
        self.conv1 = nn.Conv2d(
            num_input_images * 3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def resnet_multiimage_input(num_layers, pretrained=False, num_input_images=1):
    """Constructs a ResNet model.
    Args:
        num_layers (int): Number of resnet layers. Must be 18 or 50
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        num_input_images (int): Number of frames stacked as input
    """
    assert num_layers in [18, 50], "Can only run with 18 or 50 layer resnet"
    blocks = {18: [2, 2, 2, 2], 50: [3, 4, 6, 3]}[num_layers]
    block_type = {18: models.resnet.BasicBlock, 50: models.resnet.Bottleneck}[num_layers]
    model = ResNetMultiImageInput(block_type, blocks, num_input_images=num_input_images)

    if pretrained:
        print("Loading pre-trained weight of ResNet, but have you checked the input normalization")
        loaded = model_zoo.load_url(models.resnet.model_urls['resnet{}'.format(num_layers)])
        loaded['conv1.weight'] = torch.cat(
            [loaded['conv1.weight']] * num_input_images, 1) / num_input_images
        model.load_state_dict(loaded)
    return model



class ResnetEncoder(nn.Module):
    """Pytorch module for a resnet encoder
    """
    def __init__(self, num_layers, pretrained, num_input_images=1):
        super(ResnetEncoder, self).__init__()

        self.num_ch_enc = np.array([64, 64, 128, 256, 512])

        resnets = {18: models.resnet18,
                   34: models.resnet34,
                   50: models.resnet50,
                   101: models.resnet101,
                   152: models.resnet152}

        if num_layers not in resnets:
            raise ValueError("{} is not a valid number of resnet layers".format(num_layers))

        if num_input_images > 1:
            self.encoder = resnet_multiimage_input(num_layers, pretrained, num_input_images)
        else:
            if pretrained:
                print("Loading pre-trained weight of ResNet, but have you checked the input normalization")

            self.encoder = resnets[num_layers](pretrained)

        if num_layers > 34:
            self.num_ch_enc[1:] *= 4

    def forward(self, input_image):
        self.features = []
        #x = (input_image - 0.45) / 0.225
        x = self.encoder.conv1(input_image)
        x = self.encoder.bn1(x)
        self.features.append(self.encoder.relu(x))
        self.features.append(self.encoder.layer1(self.encoder.maxpool(self.features[-1])))
        self.features.append(self.encoder.layer2(self.features[-1]))
        self.features.append(self.encoder.layer3(self.features[-1]))
        self.features.append(self.encoder.layer4(self.features[-1]))

        return self.features

class PoseDecoder(nn.Module):
    def __init__(self, num_ch_enc, num_input_features, num_frames_to_predict_for=None, stride=1):
        super(PoseDecoder, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[-1], 256, 1)
        self.convs[("pose", 0)] = nn.Conv2d(num_input_features * 256, 256, 3, stride, 1)
        self.convs[("pose", 1)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("pose", 2)] = nn.Conv2d(256, 6 * num_frames_to_predict_for, 1)

        self.relu = nn.ReLU()

        self.net = nn.ModuleList(list(self.convs.values()))

    def forward(self, input_features):

        last_features = [f[-1] for f in input_features]

        cat_features = [self.relu(self.convs["squeeze"](f)) for f in last_features]
        cat_features = torch.cat(cat_features, 1)

        out = cat_features
        for i in range(3):
            out = self.convs[("pose", i)](out)
            if i != 2:
                out = self.relu(out)

        out = out.mean(3).mean(2)

        out = 0.001 * out.view(-1, self.num_frames_to_predict_for, 1, 6)
        axisangle = out[..., :3]
        translation = out[..., 3:]

        return axisangle, translation


class NIT_PoseNetwork(nn.Module):

    def __init__(self):
        super(NIT_PoseNetwork,self).__init__()

        self.encoder = ResnetEncoder(18, False, num_input_images = 2)
        # self.encoder.num_ch_enc = np.array([64, 64, 128, 256, 512])
        self.decoder = PoseDecoder(np.array([64, 64, 128, 256, 512]), num_frames_to_predict_for = 1,  num_input_features = 1 )

    def forward(self,query_image, reference_image, feat = False):
        image_pair = torch.cat((query_image, reference_image), dim = 1)        
        features = self.encoder(image_pair)
        axis_angle, translation = self.decoder([features])
        outputs = transformation_from_parameters(axis_angle[:, 0], translation[:, 0])

        if feat:
            return features, outputs
        return outputs



import numpy as np
import torch

def transformation_from_parameters(axisangle, translation, invert=False):
    """Convert the network's (axisangle, translation) output into a 4x4 matrix
    """
    R = rot_from_axisangle(axisangle)
    t = translation.clone()

    if invert:
        R = R.transpose(1, 2)
        t *= -1

    T = get_translation_matrix(t)

    if invert:
        M = torch.matmul(R, T)
    else:
        M = torch.matmul(T, R)

    return M


def get_translation_matrix(translation_vector):
    """Convert a translation vector into a 4x4 transformation matrix
    """
    T = torch.zeros(translation_vector.shape[0], 4, 4).to(device=translation_vector.device)

    t = translation_vector.contiguous().view(-1, 3, 1)

    T[:, 0, 0] = 1
    T[:, 1, 1] = 1
    T[:, 2, 2] = 1
    T[:, 3, 3] = 1
    T[:, :3, 3, None] = t

    return T


def rot_from_axisangle(vec):
    """Convert an axisangle rotation into a 4x4 transformation matrix
    (adapted from https://github.com/Wallacoloo/printipi)
    Input 'vec' has to be Bx1x3
    """
    angle = torch.norm(vec, 2, 2, True)
    axis = vec / (angle + 1e-7)

    ca = torch.cos(angle)
    sa = torch.sin(angle)
    C = 1 - ca

    x = axis[..., 0].unsqueeze(1)
    y = axis[..., 1].unsqueeze(1)
    z = axis[..., 2].unsqueeze(1)

    xs = x * sa
    ys = y * sa
    zs = z * sa
    xC = x * C
    yC = y * C
    zC = z * C
    xyC = x * yC
    yzC = y * zC
    zxC = z * xC

    rot = torch.zeros((vec.shape[0], 4, 4)).to(device=vec.device)

    rot[:, 0, 0] = torch.squeeze(x * xC + ca)
    rot[:, 0, 1] = torch.squeeze(xyC - zs)
    rot[:, 0, 2] = torch.squeeze(zxC + ys)
    rot[:, 1, 0] = torch.squeeze(xyC + zs)
    rot[:, 1, 1] = torch.squeeze(y * yC + ca)
    rot[:, 1, 2] = torch.squeeze(yzC - xs)
    rot[:, 2, 0] = torch.squeeze(zxC - ys)
    rot[:, 2, 1] = torch.squeeze(yzC + xs)
    rot[:, 2, 2] = torch.squeeze(z * zC + ca)
    rot[:, 3, 3] = 1

    return rot



class AutoEncoder(nn.Module):

    def __init__(self):
        super(AutoEncoder,self).__init__()
        self.encoder = ResnetEncoder(18, True)
        self.decoder_r = UNetDecoder(self.encoder.num_ch_enc, [0, 1, 2, 3])
        self.decoder_s = UNetDecoder(self.encoder.num_ch_enc, [0, 1, 2, 3], num_output_channels = 1)
        self.decoder_color = ColorDecoder(self.encoder.num_ch_enc,)

        #self.gamma = nn.Parameter(torch.tensor(2.2))

    def forward(self,x):
        features = self.encoder(x)
        outputs_r = self.decoder_r(features)
        outputs_s = self.decoder_s(features)
        outputs_color = self.decoder_color([features])



        return outputs_r, outputs_s,outputs_color


class UNetDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=3, use_skips=True, use_activation=False):
        super(UNetDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = 'nearest'
        self.scales = scales

        self.use_activation = use_activation

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])

        # decoder
        self.convs = OrderedDict()
        for i in range(4, -1, -1):
            # upconv_0
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        for s in self.scales:
            self.convs[("outconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)

        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}

        # decoder
        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = [upsample(x)]
            if self.use_skips and i > 0:
               #print(x[0].shape,input_features[i-1].shape)
                reshaped_input_feat = interpolate2d_as(input_features[i-1],x[0])
                x += [reshaped_input_feat]                    
            
            x = torch.cat(x, 1)
            x = self.convs[("upconv", i, 1)](x)
            if i in self.scales:
                if self.use_activation:
                    self.outputs[("output", i)] = self.sigmoid(self.convs[("outconv", i)](x))
                else:
                    self.outputs[("output", i)] = self.convs[("outconv", i)](x)
                #self.outputs[("disp", i)] = self.convs[("dispconv", i)](x)

        return self.outputs


class ColorDecoder(nn.Module):
    def __init__(self, num_ch_enc, stride=1):
        super(ColorDecoder, self).__init__()

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(num_ch_enc[-1], 256, 1)
        self.convs[("color", 0)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("color", 1)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("color", 2)] = nn.Conv2d(256, 3, 1)

        self.relu = nn.ReLU()

        self.net = nn.ModuleList(list(self.convs.values()))

    def forward(self, input_features):

        last_features = [f[-1] for f in input_features]

        cat_features = [self.relu(self.convs["squeeze"](f)) for f in last_features]
        cat_features = torch.cat(cat_features, 1)

        out = cat_features
        for i in range(3):
            out = self.convs[("color", i)](out)
            if i != 2:
                out = self.relu(out)
        out = out.mean(3).mean(2)

        return out


# ====== 在 nit.py 里新增：MoE 解码器（粘贴到 DepthDecoder 后面）======

class _MoEHeads(nn.Module):
    """
    对单个 scale 的 decoder feature x (B,C,H,W)：
      expert1: pixel-wise affine (B,2,H,W)
      expert2: patch-wise affine (B,2,H,W) -> patch pooling -> upsample
      expert3: depth-bin affine：预测每个 bin 的 shift/scale 标量，再按深度权重混合成像素级
      gate: 3 experts 的 softmax 权重图 (B,3,H,W)
    输出：affine (B,2,H,W), gate (B,3,H,W), aux(ent, bal)
    """
    def __init__(self, in_ch: int, num_bins: int = 3, patch: int = 8,
                 min_depth: float = 0.1, max_depth: float = 80.0):
        super().__init__()
        self.num_bins = int(num_bins)
        self.patch = int(patch)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)

        self.pixel_head = Conv3x3(in_ch, 2)
        self.patch_head = Conv3x3(in_ch, 2)
        self.gate_head  = Conv3x3(in_ch, 3)

        self.bin_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 2 * self.num_bins)  # (B,2K): shift_bins + scale_bins
        )

        # 用“归一化深度”(0~1)做 bins 更稳：centers 初始化在 (0.15~0.85)
        self.bin_centers = nn.Parameter(torch.linspace(0.15, 0.85, steps=self.num_bins))
        self.tau = nn.Parameter(torch.tensor(5.0))  # 温度
        self.softplus = nn.Softplus()

    def _split_affine(self, a2: torch.Tensor):
        shift = a2[:, 0:1, :, :]
        scale = self.softplus(a2[:, 1:2, :, :]) + 1e-4  # 保证为正
        return shift, scale

    def _norm_depth(self, depth: torch.Tensor):
        # depth -> [0,1]，避免 |d-center| 太大导致 softmax 崩
        d = torch.clamp(depth, min=self.min_depth, max=self.max_depth)
        d = (d - self.min_depth) / max(1e-6, (self.max_depth - self.min_depth))
        return torch.clamp(d, 0.0, 1.0)

    def forward(self, x: torch.Tensor, depth: torch.Tensor | None):
        B, C, H, W = x.shape

        # expert1: pixel-wise
        pix = self.pixel_head(x)
        pix_shift, pix_scale = self._split_affine(pix)

        # expert2: patch-wise
        pat = self.patch_head(x)
        pat_shift, pat_scale = self._split_affine(pat)

        p = max(1, int(self.patch))
        if p > 1:
            pat_shift_pool = F.avg_pool2d(pat_shift, kernel_size=p, stride=p, ceil_mode=True)
            pat_scale_pool = F.avg_pool2d(pat_scale, kernel_size=p, stride=p, ceil_mode=True)
            pat_shift = F.interpolate(pat_shift_pool, size=(H, W), mode="nearest")
            pat_scale = F.interpolate(pat_scale_pool, size=(H, W), mode="nearest")

        # expert3: depth-bin
        bin_params = self.bin_fc(x)  # (B,2K)
        K = self.num_bins
        bin_shift = bin_params[:, :K].view(B, K, 1, 1)
        bin_scale_raw = bin_params[:, K:].view(B, K, 1, 1)
        bin_scale = self.softplus(bin_scale_raw) + 1e-4

        if depth is None:
            w = torch.full((B, K, H, W), 1.0 / K, device=x.device, dtype=x.dtype)
        else:
            if depth.shape[-2:] != (H, W):
                depth = F.interpolate(depth, size=(H, W), mode="bilinear", align_corners=False)
            d = self._norm_depth(depth).repeat(1, K, 1, 1)  # (B,K,H,W)
            centers = self.bin_centers.view(1, K, 1, 1).to(device=x.device, dtype=x.dtype)
            tau = torch.clamp(self.tau, min=0.1)
            logits = -tau * torch.abs(d - centers)
            w = torch.softmax(logits, dim=1)

        dep_shift = (w * bin_shift).sum(dim=1, keepdim=True)  # (B,1,H,W)
        dep_scale = (w * bin_scale).sum(dim=1, keepdim=True)  # (B,1,H,W)

        # gate
        gate_logits = self.gate_head(x)          # (B,3,H,W)
        gate = torch.softmax(gate_logits, dim=1) # (B,3,H,W)
        g1, g2, g3 = gate[:, 0:1], gate[:, 1:2], gate[:, 2:3]

        # fuse shift/scale
        shift = g1 * pix_shift + g2 * pat_shift + g3 * dep_shift
        scale = g1 * pix_scale + g2 * pat_scale + g3 * dep_scale
        affine = torch.cat([shift, scale], dim=1)  # (B,2,H,W)

        # aux losses
        eps = 1e-8
        ent = (gate * torch.log(gate + eps)).sum(dim=1).mean()   # = -H，越小越鼓励高熵
        mean_g = gate.mean(dim=(0, 2, 3))                        # (3,)
        bal = ((mean_g - (1.0 / 3.0)) ** 2).sum()

        aux = {"ent": ent, "bal": bal, "mean_g": mean_g.detach()}
        return affine, gate, aux


class MoEDepthDecoder(nn.Module):
    """
    结构沿用你 nit.py 里的 DepthDecoder 解码流程（upconv + upsample），
    但在每个 scale 输出 affine 时，改为 MoEHeads 融合，并返回 moe_aux_loss。
    """
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=2,
                 use_skips=False, num_bins=3, patch_base=8,
                 min_depth=0.1, max_depth=80.0):
        super().__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.scales = list(scales)
        self.num_ch_enc = np.array(num_ch_enc)
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])

        self.convs = OrderedDict()
        for i in range(4, -1, -1):
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        self.moe = nn.ModuleDict()
        for s in self.scales:
            patch = max(1, int(patch_base // (2 ** int(s))))
            self.moe[str(s)] = _MoEHeads(
                in_ch=int(self.num_ch_dec[int(s)]),
                num_bins=int(num_bins),
                patch=int(patch),
                min_depth=float(min_depth),
                max_depth=float(max_depth),
            )

        self.decoder = nn.ModuleList(list(self.convs.values()))

    def forward(self, input_features, depth_pyramid=None):
        outputs = {}
        aux_ent = 0.0
        aux_bal = 0.0

        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = [upsample(x)]
            if self.use_skips and i > 0:
                reshaped = interpolate2d_as(input_features[i - 1], x[0])
                x += [reshaped]
            x = torch.cat(x, 1)
            x = self.convs[("upconv", i, 1)](x)

            if i in self.scales:
                depth_i = None
                if depth_pyramid is not None:
                    if isinstance(depth_pyramid, dict):
                        depth_i = depth_pyramid.get(i, None)
                    elif i < len(depth_pyramid):
                        depth_i = depth_pyramid[i]

                affine, gate, aux = self.moe[str(i)](x, depth_i)
                outputs[("output", i)] = affine
                aux_ent = aux_ent + aux["ent"]
                aux_bal = aux_bal + aux["bal"]

        moe_aux_loss = aux_ent + aux_bal
        return outputs, moe_aux_loss
