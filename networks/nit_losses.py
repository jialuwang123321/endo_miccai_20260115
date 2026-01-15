import torch
import torch.nn as nn
import torch.nn.functional as tf
import math
# from mapping.oxford.demon.training.warping import WarpingLayer,WarpingLayerStereo, get_pixelgrid
# from mapping.local_scr.helpers.interpolation import interpolate2d_as
# from mapping.oxford.datasets.utils import rescale_camera_mat,downsample_img


def get_pixelgrid(b, h, w,homogenous=False):
    grid_h = torch.linspace(0.0, w - 1, w).view(1, 1, 1, w).expand(b, 1, h, w)
    grid_v = torch.linspace(0.0, h - 1, h).view(1, 1, h, 1).expand(b, 1, h, w)
    if homogenous:
        ones = torch.ones_like(grid_h)
        pixelgrid = torch.cat((grid_h, grid_v, ones), dim=1).float().cuda()
    else:
        pixelgrid = torch.cat((grid_h, grid_v), dim=1).float().cuda()
    return pixelgrid

def pts2pixel(pts, intrinsics):

    b, _, h, w = pts.size()
    proj_pts = torch.matmul(intrinsics, pts.view(b, 3, -1))
    pixels_mat = proj_pts.div(proj_pts[:, 2:3, :] + 1e-8)[:, 0:2, :]

    return pixels_mat.view(b, 2, h, w)

class WarpingLayer(nn.Module):

    def __init__(self):
        super(WarpingLayer, self).__init__()

    def forward(self, x, scene_coords, intrinsics, residual = None):

        _, _, h_x, w_x = x.size()

        coord = pts2pixel(scene_coords, intrinsics)
        if not residual is None:
            coord = coord + residual
        norm_coord_w = coord[:, 0:1, :, :] / (w_x - 1) * 2 - 1
        norm_coord_h = coord[:, 1:2, :, :] / (h_x - 1) * 2 - 1
        pixels = torch.cat((norm_coord_w, norm_coord_h), dim=1)

        grid = pixels.transpose(1, 2).transpose(2, 3)
        x_warp = tf.grid_sample(x, grid)

        return x_warp 


def interpolate2d_as(inputs, target_as, mode="bilinear"):
    _, _, h, w = target_as.size()
    return tf.interpolate(inputs, [h, w], mode=mode, align_corners=True)

def rescale_camera_mat(camera_mat, new_shape, original_shape =(256, 512)):

    scale_x = new_shape[1] / original_shape[1]
    scale_y = new_shape[0] / original_shape[0]

    row_1 = camera_mat[:,0, :] * scale_x
    row_2 = camera_mat[:,1, :] * scale_y
    row_3 = camera_mat[:,2, :]

    new_camera_mat = torch.stack((row_1, row_2, row_3), dim = 1)

    return new_camera_mat

def downsample_img(img, num_scales):
    down_sampled_imgs = [img]
    #down_sampled_imgs = []
    for i in range(num_scales-1):
        offset = 2**i
        length = 2*2**i
        sample =  img[:,:,offset::length, offset::length]
        down_sampled_imgs.append(sample)
    return down_sampled_imgs

def disp_to_depth(disp, min_depth, max_depth):
    """Convert network's sigmoid output into depth prediction
    The formula for this conversion is given in the 'additional considerations'
    section of the paper.
    """
    min_disp = 1 / max_depth
    max_disp = 1 / min_depth
    scaled_disp = min_disp + (max_disp - min_disp) * disp
    depth = 1 / scaled_disp
    return scaled_disp, depth


def get_smooth_loss(disp, img):
    """Computes the smoothness loss for a disparity image
    The color image is used for edge-aware smoothness
    """
    grad_disp_x = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
    grad_disp_y = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])

    grad_img_x = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True)
    grad_img_y = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True)

    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)

    return grad_disp_x.mean() + grad_disp_y.mean()

def get_scene_coordaintes( pixel_grid, camera_mat, depth, pose):

    shape = depth.shape
    # print('depth shape:', depth.shape)
    pixel_grid = pixel_grid.reshape(shape[0], 3, -1)
    # print('camera_mat =', camera_mat)
    # print('camera_mat shape:', camera_mat.shape)
    camera_coords = torch.matmul(camera_mat.inverse(), pixel_grid)
    re_depth = depth.reshape(depth.shape[0], 1, -1)
    camera_coords = camera_coords * re_depth
    ones = torch.ones(camera_coords.shape[0], 1, camera_coords.shape[2]).cuda()
    camera_coords = torch.cat((camera_coords, ones), dim = 1)
    scene_coords = torch.matmul(pose, camera_coords)  

    #invalid_pixels for each dimension
    #zero_depth = (re_depth == 0).repeat(1,3,1)
    #max_depth = (re_depth > 100).repeat(1,3,1)

    scene_coords = scene_coords[:,:3,:]
    #scene_coords[zero_depth] = 0
    #scene_coords[max_depth] = 0
    scene_coords = scene_coords.reshape(shape[0], 3, shape[2], shape[3])

    return scene_coords



def _SSIM(x, y):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = nn.AvgPool2d(3, 1)(x)
    mu_y = nn.AvgPool2d(3, 1)(y)
    mu_x_mu_y = mu_x * mu_y
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)

    sigma_x = nn.AvgPool2d(3, 1)(x * x) - mu_x_sq
    sigma_y = nn.AvgPool2d(3, 1)(y * y) - mu_y_sq
    sigma_xy = nn.AvgPool2d(3, 1)(x * y) - mu_x_mu_y

    SSIM_n = (2 * mu_x_mu_y + C1) * (2 * sigma_xy + C2)
    SSIM_d = (mu_x_sq + mu_y_sq + C1) * (sigma_x + sigma_y + C2)
    SSIM = SSIM_n / SSIM_d

    SSIM_img = torch.clamp((1 - SSIM) / 2, 0, 1)

    return tf.pad(SSIM_img, pad=(1, 1, 1, 1), mode='constant', value=0)

    


class PhotoLoss(nn.Module):
    
    def __init__(self, args):

        super(PhotoLoss, self).__init__()
        print('Photometric losses')
        self.wapring_module = WarpingLayer()
        original_size = torch.tensor((args.img_height,args.img_width)).float()
        self.original_size = torch.unsqueeze(original_size,0).repeat(args.batch_size,1).cuda()
        self.multi_scale_pixel_grids = []

        for scale in range(args.num_scales):
            pixel_grid = get_pixelgrid(args.batch_size, args.img_height//2**scale, args.img_width//2**scale, homogenous = True)
            self.multi_scale_pixel_grids.append(pixel_grid)


    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss
    
    def forward(self, query_image, reference_image, multi_scale_inv_depth_maps, pose, camera_mat):

        loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):
            #estimate scene coordinates
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            pixel_grid = self.multi_scale_pixel_grids[scale]
            scaled_camera_mat = rescale_camera_mat(camera_mat, shape[2:])
            scene_coords = get_scene_coordaintes(pixel_grid, scaled_camera_mat, depth, pose)
            
            #calculate loss
            scaled_query_image = tf.interpolate(query_image, scene_coords.shape[-2:], mode='bilinear', align_corners=True)
            scaled_reference_image = tf.interpolate(reference_image, scene_coords.shape[-2:], mode='bilinear', align_corners=True)
            photo_loss = self.photometric_loss(scaled_query_image, scaled_reference_image, scene_coords, scaled_camera_mat)

            loss += photo_loss.mean()

        return loss

class PhotoLossFull(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossFull, self).__init__()
        print('Full Scale Photometric losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)


    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def forward(self, query_image, reference_image, multi_scale_inv_depth_maps, pose, camera_mat):

        loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):
            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='area')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, pose)
            photo_loss = self.photometric_loss(query_image, reference_image, scene_coords, camera_mat)
            loss += photo_loss.mean()

        return loss
class PhotoLossMD2(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossMD2, self).__init__()
        print('Full Scale Photometric losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, camera_mat):

        total_loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='area')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])
                photo_loss = self.photometric_loss(query_image, reference_images[j], scene_coords, camera_mat)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        return total_loss

class PhotoLossRobust(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossRobust, self).__init__()
        print('Full Scale Photometric losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        scale = torch.clamp(scale, min = 0.0)
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat, day=False, loss_viz = False):

        total_loss = 0.0
        all_photo_losses = []
        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_nit(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)
            all_photo_losses.append(torch.cat(photo_losses, dim = 1))
            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)
            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        if loss_viz:
            return total_loss ,all_photo_losses[0]

        return total_loss #+ disp_smoothness_loss * 1e-3

class PhotoLossRobustResiduals(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossRobustResiduals, self).__init__()
        print('Full Scale Photometric losses with Residuals')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss



    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

        #disparity smoothness loss
        disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)
        

        return total_loss + residual_sparsity_loss * 1e-3 + disp_smoothness_loss * 1e-3


class PhotoLossRobustDenoiser(nn.Module):
    
    def __init__(self, args,denoiser):

        super(PhotoLossRobustDenoiser, self).__init__()
        print('Full Scale Photometric Denoising losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.denoiser = denoiser

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        query_image = torch.pow(query_image, self.args.inv_gamma)
        warped_image = torch.pow(warped_image, self.args.inv_gamma)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat):

        total_loss = 0.0

        with torch.no_grad():

            query_image = self.denoiser(query_image)
            reference_images = [self.denoiser(reference_image) for reference_image in reference_images]

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_nit(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        return total_loss,query_image,reference_images #+ disp_smoothness_loss * 1e-3
        
class PhotoLossRobustResidualsDenoiser(nn.Module):
    
    def __init__(self, args, denoiser):

        super(PhotoLossRobustResidualsDenoiser, self).__init__()
        print('Full Scale Photometric losses with Residuals')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.denoiser = denoiser

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss



    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0
        with torch.no_grad():

            query_image = self.denoiser(query_image)
            reference_images = [self.denoiser(reference_image) for reference_image in reference_images]


        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

        #disparity smoothness loss
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)
        

        return total_loss + residual_sparsity_loss * 1e-2 #+ disp_smoothness_loss * 1e-3

class RobustLosses(nn.Module):
    
    def __init__(self, args, denoiser):

        super(RobustLosses, self).__init__()
        print('Full Scale RobustLosses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.denoiser = denoiser

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            #mean_disp = disp.mean(2, True).mean(3, True)
            #norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss

    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0
        with torch.no_grad():

            query_image = self.denoiser(query_image)
            reference_images = [self.denoiser(reference_image) for reference_image in reference_images]


        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

        #disparity smoothness loss
        disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)
        

        return total_loss + residual_sparsity_loss * 5e-3 + disp_smoothness_loss * 1e-3

        #1e-3 works with the wider baseline
        #5e-3 for the normal baseline



class DayNightRobustLosses(nn.Module):
    
    def __init__(self, args, denoiser):

        super(DayNightRobustLosses, self).__init__()
        print('Full Scale DayNightRobustLosses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.denoiser = denoiser

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss



    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat,day=False):

        total_loss = 0.0
        
        if day:
            with torch.no_grad():
                day_q_img, night_q_img = torch.chunk(query_image, 2, dim = 0)
                night_q_img = self.denoiser(night_q_img)
                query_image = torch.cat((day_q_img, night_q_img), dim = 0)

                for i in range(len(reference_images)):
                    day_r_img, night_r_img = torch.chunk(reference_images[i], 2, dim = 0)
                    night_r_img = self.denoiser(night_r_img)
                    reference_images[i] = torch.cat((day_r_img, night_r_img), dim = 0)

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

        #disparity smoothness loss
        disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)
        
        #use 1e-3 with 1m metric seperation 
        #use 5e-3 with 0.5m metric seperation
        return total_loss + residual_sparsity_loss * 1e-3 + disp_smoothness_loss * 1e-3


########################## PLAY GROUND ##############################################
class PhotoLossRobust4Channel(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossRobust4Channel, self).__init__()
        print('Full Scale Photometric losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        scale = changes[:,0:1,:,:]
        shift = changes[:,1:4,:,:]

        scale = torch.clamp(scale, min = 0.0)
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat, day=False, loss_viz = False):

        total_loss = 0.0
        all_photo_losses = []
        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_nit(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)
            all_photo_losses.append(torch.cat(photo_losses, dim = 1))
            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)
            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        if loss_viz:
            return total_loss ,all_photo_losses[0]

        return total_loss #+ disp_smoothness_loss * 1e-3
class PhotoLossStereo(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossStereo, self).__init__()
        print('Full Scale Stereo Losses')
        self.wapring_module = WarpingLayerStereo()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

        self.debug = args.debug

    def photometric_loss(self, query_image, reference_image, pixel_coords):

        warped_image = self.wapring_module(reference_image, pixel_coords)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return l1_loss, ssim_loss, photo_loss


    def forward(self, query_image, reference_image, mutli_scale_disaprity_maps, left = True):

        total_loss = 0.0
        photo_losses = []
        all_l1_losses = []
        all_ssim_losses = []
        for scale, inv_depth in enumerate(mutli_scale_disaprity_maps):
            disparity_map = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            if left: disparity_map = disparity_map * -0.3 * self.args.img_width
            else: disparity_map = disparity_map * 0.3 * self.args.img_width

            opposite_stereo_pixel_grid = self.pixel_grid.clone()
            opposite_stereo_pixel_grid[:,0:1,:,:] = opposite_stereo_pixel_grid[:,0:1,:,:] + disparity_map

            l1,ssim , photo_loss = self.photometric_loss(query_image, reference_image, opposite_stereo_pixel_grid)
            photo_losses.append(photo_loss)
            all_l1_losses.append(l1)
            all_ssim_losses.append(ssim)
            total_loss = total_loss + photo_loss.mean()

        total_loss /= len(mutli_scale_disaprity_maps)

        if self.debug:
            return total_loss, photo_losses, all_l1_losses, all_ssim_losses
        return total_loss

class PhotoLossContrast(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossContrast, self).__init__()
        print('Full Scale PhotoLossContrast')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss
    
    def photometric_loss_contrast(self, query_image, reference_image, scene_coords, camera_mat, contrast):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        warped_image = torch.clamp(warped_image * contrast, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat, day=False,loss_viz = False):

        total_loss = 0.0

        all_photo_losses = []

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_contrast(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)

            all_photo_losses.append(torch.cat(photo_losses,dim=1))
            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        if loss_viz:
            return total_loss, all_photo_losses[0]

        return total_loss, #+ disp_smoothness_loss * 1e-3

class PhotoLossBrightness(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossBrightness, self).__init__()
        print('Full Scale PhotoLossContrast')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss
    
    def photometric_loss_brightness(self, query_image, reference_image, scene_coords, camera_mat, brightness):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        warped_image = torch.clamp(warped_image + brightness, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat, day=False):

        total_loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_brightness(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        return total_loss #+ disp_smoothness_loss * 1e-3




# from mapping.oxford.demon.training.gan import GANLoss,NLayerDiscriminator
# from packages.RNW.components import freeze_model, unfreeze_model, ImagePool, get_smooth_loss

class PBRLoss(nn.Module):
    
    def __init__(self, day_dispnet, args):

        super(PBRLoss, self).__init__()
        print('Using PBRLoss losses')

        self.day_dispnet = day_dispnet
        self.args = args
        self.args.use_position_map = False
        # components
        self.gan_loss = GANLoss('lsgan')
        self.image_pool = ImagePool(50)

        in_chs_D = 3 if self.args.use_position_map else 1
        self.D = NLayerDiscriminator(in_chs_D, n_layers=3)

        # register image coordinates
        if self.args.use_position_map:
            h, w = self.args.img_height, self.args.img_width
            height_map = torch.arange(h).view(1, 1, h, 1).repeat(1, 1, 1, w) / (h - 1)
            width_map = torch.arange(w).view(1, 1, 1, w).repeat(1, 1, h, 1) / (w - 1)

            self.register_buffer('height_map', height_map)#, persistent=False)
            self.register_buffer('width_map', width_map)#, persistent=False)


    def generate_gan_outputs(self, day_inputs, outputs):
        # (n, 1, h, w)
        night_disp = outputs[0]
        with torch.no_grad():
            day_disp = self.day_dispnet(day_inputs)[0]
        # remove scale
        night_disp = night_disp / night_disp.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
        day_disp = day_disp / day_disp.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)

        # image coordinates
        if self.args.use_position_map:
            n = night_disp.shape[0]
            height_map = self.height_map.repeat(n, 1, 1, 1)
            width_map = self.width_map.repeat(n, 1, 1, 1)
        else:
            height_map = None
            width_map = None
        # return
        return day_disp, night_disp, height_map, width_map

    def compute_G_loss(self, night_disp, height_map, width_map):
        G_loss = 0.0
        #
        # Compute G loss
        #
        freeze_model(self.D)
        if self.args.use_position_map:
            fake_day = torch.cat([height_map, width_map, night_disp], dim=1)
        else:
            fake_day = night_disp
        G_loss += self.gan_loss(self.D(fake_day), True)

        return G_loss

    def compute_D_loss(self, day_disp, night_disp, height_map, width_map):
        D_loss = 0.0
        #
        # Compute D loss
        #
        unfreeze_model(self.D)
        if self.args.use_position_map:
            real_day = torch.cat([height_map, width_map, day_disp], dim=1)
            fake_day = torch.cat([height_map, width_map, night_disp.detach()], dim=1)
        else:
            real_day = day_disp
            fake_day = night_disp.detach()
        # query
        fake_day = self.image_pool.query(fake_day)
        # compute loss
        D_loss += self.gan_loss(self.D(real_day), True)
        D_loss += self.gan_loss(self.D(fake_day), False)

        return D_loss

    def forward(self,night_inputs, night_outputs, day_inputs):

        day_disp, night_disp, height_map, width_map = self.generate_gan_outputs(day_inputs, night_outputs)
        # compute loss
        G_loss = self.compute_G_loss(night_disp, height_map, width_map)

        D_loss = self.compute_D_loss(day_disp, night_disp, height_map, width_map)

        return G_loss, D_loss, day_disp


#######################################

class PhotoLossRobustResidualsNonIden(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossRobustResidualsNonIden, self).__init__()
        print('Full Scale Photometric losses with Residuals and no identity loss')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss



    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            #identity_loss = self.auto_masking_losses(query_image, reference_images)
            #photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

    
        return total_loss + residual_sparsity_loss * 1e-2

class PhotoLossRobustDenoiseGamma(nn.Module):
    
    def __init__(self, args,denoiser):

        super(PhotoLossRobustDenoiseGamma, self).__init__()
        print('Full Scale Photometric Denoising losses with GAMMA')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.denoiser = denoiser

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss



    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        query_image = torch.pow(query_image, self.args.inv_gamma)
        reference_images = [torch.pow(reference_image, self.args.inv_gamma) for reference_image in reference_images]
        
        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        return loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, camera_mat):

        total_loss = 0.0

        with torch.no_grad():

            query_image = self.denoiser(query_image)
            reference_images = [self.denoiser(reference_image) for reference_image in reference_images]

            query_image = torch.clamp(query_image, min = 0., max = 1.)
            reference_images = [torch.clamp(reference_image, min = 0., max = 1.) for reference_image in reference_images]


            #query_image = torch.pow(query_image, self.args.inv_gamma)
            #reference_images = [torch.pow(reference_image, self.args.inv_gamma) for reference_image in reference_images]

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_nit(query_image, reference_images[j], scene_coords, camera_mat, light_changes)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        #disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)

        return total_loss,query_image,reference_images #+ disp_smoothness_loss * 1e-3

class PhotoLossRobustResiduals_2(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossRobustResiduals_2, self).__init__()
        print('Full Scale Photometric losses with Residuals inv residals loss ')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args
        self.tanh = nn.Tanh()

        self.sparsity_weight = nn.Parameter(torch.tensor(10.).float().cuda())


    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss

    def disparity_smoothness_loss(self, disp_maps, image):

        loss = torch.zeros(1).cuda().float()
        for scale, disp in enumerate(disp_maps):
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            color = tf.interpolate(image, disp.shape[2:], mode='bilinear')
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += smooth_loss / (2 ** scale)

        loss /= len(disp_maps)
        return loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss

    def process_residuals(self, residuals):

        
        final_residuals = []

        for j in range(self.args.seq_length - 1):
            curr_residuals = []
            for res in residuals[j]:
                b, c,  h , w = res.shape
                res = self.tanh(2.5*res)

                max_flow_u, max_flow_v = w * 0.3, h * 0.3
                flow_u = res[:,0:1,:,:] * max_flow_u
                flow_v = res[:,1:2,:,:] * max_flow_v
                final_res = torch.cat([flow_u, flow_v], dim = 1)
                curr_residuals.append(final_res)

            final_residuals.append(curr_residuals)

        return final_residuals


    def inv_flow_sparsity_loss(self,multi_scale_flows):


        total_loss = torch.zeros(1).cuda().float()

        for scale, flow in enumerate(multi_scale_flows):

            #this loss is assumes that max flow will be 0.3*width and 0.3*height in u, v directions
            #shape = flow.shape
            #u, v = flow[:,0:1,:,:], flow[:,1:2,:,:]
            #u_abs = torch.abs(u) #/ (shape[3] * 0.3)
            #v_abs = torch.abs(v) #/ (shape[2] * 0.3)

            #inv_u_abs = 1./((u_abs + 1e-24) * (2**scale))
            #inv_v_abs = 1./((v_abs + 1e-24) * (2**scale))

            #inv_u_abs = torch.clamp(inv_u_abs, min = 0.005, max = 20)
            #inv_v_abs = torch.clamp(inv_v_abs, min = 0.005, max = 20)

            #inv_u_abs_mean = inv_u_abs.mean(3, True).mean(2, True)
            #inv_v_abs_mean = inv_v_abs.mean(3, True).mean(2, True)

            #inv_u_abs_mean = torch.mean(inv_u_abs_mean)
            #inv_v_abs_mean = torch.mean(inv_v_abs_mean)
            #loss = torch.mean(inv_u_abs_mean + inv_v_abs_mean)

            flow = torch.norm(flow, p = 2, dim = 1)
            inv_flow = 1./(flow + 1e-24)
            inv_flow = torch.clamp(inv_flow, min = 0.005, max = 20)
            loss = inv_flow.mean()
            total_loss += loss

        return total_loss
        
    


    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss


    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0

        #process the residuals to normalize them between -1 and 1 and scale them with the width values
        #residuals = self.process_residuals(residuals)

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            #residual_sparsity_loss += self.recon_residual_loss(residuals[j])
            residual_sparsity_loss += self.inv_flow_sparsity_loss(residuals[j])
        residual_sparsity_loss /= (self.args.seq_length - 1)

        #disparity smoothness loss
        disp_smoothness_loss = self.disparity_smoothness_loss(multi_scale_inv_depth_maps, query_image)
        

        return total_loss + residual_sparsity_loss * self.sparsity_weight + disp_smoothness_loss * 1e-3, residual_sparsity_loss


class PhotoLossFWD(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossFWD, self).__init__()
        print('Full Scale Photometric losses with all and FWD model')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.args = args

    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_nit(self, query_image, reference_image, scene_coords, camera_mat, changes):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def photometric_loss_residual(self, query_image, reference_image, scene_coords, camera_mat, changes, residual):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat, residual)
        shift = changes[:,0:1,:,:]
        scale = changes[:,1:2,:,:]
        warped_image = torch.clamp(warped_image * scale + shift, min =0., max = 1.)

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def l1_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        flow_sparsity = flow_abs.mean(1, True)
        flow_sparsity_loss = flow_sparsity.mean()

        return flow_sparsity_loss


    def sqrt_sparsity_loss(self, flow):

        flow_abs = torch.abs(flow)
        mean = flow_abs.mean(3, True).mean(2, True)
        loss = torch.mean(2 * mean * torch.sqrt(flow_abs / (mean + 1e-24) + 1))

        return loss

    def recon_residual_loss(self,residuals):

        total_loss = torch.zeros(1).float().cuda()
        for scale, residual in enumerate(residuals):

            loss = self.sqrt_sparsity_loss(residual)
            total_loss += (loss / 2**scale)

        total_loss /= len(residuals)

        return total_loss

    def feature_loss(self,original_features,predicted_features):

        total_loss = torch.zeros(1).float().cuda()
        for pred, orig in zip(predicted_features, original_features):
            error_maps = torch.pow((pred - orig),2)
            rsp_loss = torch.mean(error_maps)
            total_loss += rsp_loss

        total_loss /= len(predicted_features)

        return total_loss

    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, changes, residuals, camera_mat):

        total_loss = 0.0

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='bilinear')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                light_changes = changes[j][scale]
                light_changes = tf.interpolate(light_changes, self.pixel_grid.shape[-2:], mode='bilinear')

                recon_residual = residuals[j][scale]
                recon_residual = tf.interpolate(recon_residual, self.pixel_grid.shape[-2:], mode='bilinear')

                photo_loss = self.photometric_loss_residual(query_image, reference_images[j], scene_coords,\
                                                         camera_mat, light_changes,recon_residual)
                photo_losses.append(photo_loss)

            #for moving objects
            identity_loss = self.auto_masking_losses(query_image, reference_images)
            photo_losses.append(identity_loss)

            #for occlusions
            min_loss = self.get_min_reprojection_loss(photo_losses)
            total_loss += min_loss.mean()

        total_loss /= (self.args.num_scales * (self.args.seq_length - 1))

        #reconstruction residual loss
        residual_sparsity_loss = torch.zeros(1).float().cuda()
        for j in range(self.args.seq_length - 1):
            residual_sparsity_loss += self.recon_residual_loss(residuals[j])

        residual_sparsity_loss /= (self.args.seq_length - 1)

        return total_loss + residual_sparsity_loss * 1e-2

class BiPhotoLossFull(nn.Module):
    
    def __init__(self, args):

        super(BiPhotoLossFull, self).__init__()
        print('Full Scale Photometric losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size*2, args.img_height, args.img_width, homogenous = True)


    def photometric_loss(self, query_image, reference_image, scene_coords, camera_mat):

        warped_image = self.wapring_module(reference_image, scene_coords, camera_mat)
        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss
    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()


    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)

    def forward(self, query_image, reference_image, multi_scale_inv_depth_maps, pose, camera_mat):

        loss = 0.0
        photo_losses = []
        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):
            #estimate scene coordinates
            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='area')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, pose)
            photo_loss = self.photometric_loss(query_image, reference_image, scene_coords, camera_mat)
            auto_masking_losses = self.auto_masking_losses(query_image, [reference_image])
            photo_losses.append(photo_loss)
            photo_losses.append(auto_masking_losses)
            loss += self.get_min_reprojection_loss(photo_losses)

        return loss / len(multi_scale_inv_depth_maps)

class PhotoLossSAMPLING(nn.Module):
    
    def __init__(self, args):

        super(PhotoLossSAMPLING, self).__init__()
        print('SAMPLING based Photometric losses')
        self.wapring_module = WarpingLayer()
        self.multi_scale_pixel_grids = []
        self.args = args
        pixel_grid = get_pixelgrid(args.batch_size, args.img_height, args.img_width, homogenous = True)
        self.sampled_pixel_grids = downsample_img(pixel_grid, args.num_scales)
        

    def photometric_loss(self, original_image, warped_image):

        l1_loss = torch.abs(warped_image - original_image).mean(1,True)
        ssim_loss = _SSIM(warped_image, original_image).mean(1, True)
        photo_loss =  0.15*l1_loss + 0.85*ssim_loss
        return photo_loss
    
    def forward(self, query_image, reference_image, multi_scale_inv_depth_maps, pose, camera_mat):

        loss = 0.0

        down_sampled_query_images = downsample_img(query_image, self.args.num_scales)

        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):
            #estimate scene coordinates
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            pixel_grid = self.sampled_pixel_grids[scale]
            scene_coords = get_scene_coordaintes(pixel_grid, camera_mat, depth, pose)
            
            #warp_image
            warped_query_image = self.wapring_module(reference_image, scene_coords, camera_mat)

            #loss
            photo_loss = self.photometric_loss(down_sampled_query_images[scale], warped_query_image)

            #loss calculation
            loss += photo_loss.mean()

        return loss


class DecomposePhotoLoss(nn.Module):
    
    def __init__(self, args):

        super(DecomposePhotoLoss, self).__init__()
        print('Full Scale Decompostion  losses')
        self.wapring_module = WarpingLayer()
        self.pixel_grid = get_pixelgrid(args.batch_size, args.height, args.width, homogenous = True)
        self.args = args

    def photometric_loss(self,warped_image, query_image):

        l1_loss = torch.abs(warped_image - query_image).mean(1,True)
        #ssim_loss = _SSIM(warped_image, query_image).mean(1, True)
        #photo_loss =  0.15*l1_loss + 0.85*ssim_loss

        return l1_loss

    def get_min_reprojection_loss(self, reprojection_losses):

        #this idea is from Monodepth2; to reduce the effect of "occlusions"

        losses = torch.cat(reprojection_losses, dim = 1)
        min_losses = torch.min(losses, dim = 1)[0]
        
        return min_losses.mean()

    def auto_masking_losses(self, query_image, reference_images):
        
        #this idea is Monodepth2 to reduce the effect of "moving objects"

        losses = []
        for reference_image in reference_images:
            l1_loss = torch.abs(query_image - reference_image).mean(1,True)
            ssim_loss = _SSIM(query_image, reference_image).mean(1, True)
            identity_loss =  0.15*l1_loss + 0.85*ssim_loss
            identity_loss += torch.randn(identity_loss.shape).cuda() * 1e-5
            losses.append(identity_loss)

        return torch.cat(losses, dim = 1)


    def recompose_image(self, reflectance, shading, color):

        reflectance = reflectance / 0.4545
        shading = shading / 0.4545
        color = color / 0.4545
        shading = shading.repeat(1,3,1,1)
        color = color.view(color.shape[0], 3, 1, 1)
        image = reflectance + shading + color

        return image



    def individual_recomposition_loss(self, original_image, params):

        #query_reconstruction:
        reflectance = params[0]
        shading = params[1]
        color = params[2]

        #L = torch.mean(original_image * 255., 1).unsqueeze(1).repeat(1, scaled_query.size(1), 1,1)
        total_loss = torch.zeros(1).cuda().float()
        self.args.num_scales = 4 
        for j in range(self.args.num_scales):
            
            #recompose image
            scaled_reflectance = interpolate2d_as(reflectance[j], original_image)
            scaled_shading = interpolate2d_as(shading[j], original_image)
            recomposed_image = self.recompose_image(scaled_reflectance, scaled_shading, color)

            #loss 
            photo_loss = self.photometric_loss(original_image, recomposed_image)

            #loss
            #l1_loss = torch.abs(recomposed_image - original_image).mean(1,True)
            total_loss += photo_loss.mean()
        
        return total_loss.mean() / self.args.num_scales

    def forward(self, query_image, reference_images, multi_scale_inv_depth_maps, poses, camera_mat, query_outputs, reference_outputs):
        
        #standard losses 
        self.args.seq_length = 3
        query_loss = self.individual_recomposition_loss(query_image, query_outputs)
        ref_loss = torch.zeros(1).cuda().float()
        for r_img, r_outputs in zip(reference_images, reference_outputs):
            r_loss = self.individual_recomposition_loss(r_img, r_outputs)
            ref_loss += r_loss
        ref_loss /= (self.args.seq_length - 1)
        direct_loss = (query_loss + ref_loss) * 0.5
            
        
        # projective loss
        projective_loss = torch.zeros(1).cuda().float()
        for scale, inv_depth in enumerate(multi_scale_inv_depth_maps):

            inv_depth = tf.interpolate(inv_depth, self.pixel_grid.shape[-2:], mode='area')
            _, depth = disp_to_depth(inv_depth, 0.1, 80.0) #min is .1 m and max is 80.0 m
            shape = depth.shape
            photo_losses = []
            for j in range(self.args.seq_length - 1):
                #get the scene coordinates 
                scene_coords = get_scene_coordaintes(self.pixel_grid, camera_mat, depth, poses[j])

                ref_reflectance = reference_outputs[j][0][scale]
                query_shading, query_color = query_outputs[1][scale],query_outputs[2]

                ref_reflectance = interpolate2d_as(ref_reflectance, query_image)
                query_shading = interpolate2d_as(query_shading, query_image)
                
                wapred_query_reflectance = self.wapring_module(ref_reflectance, scene_coords, camera_mat)
                recon_query_image = self.recompose_image(wapred_query_reflectance, query_shading, query_color)

                photo_loss = self.photometric_loss(recon_query_image, query_image)

                #l1_loss = torch.abs(recon_query_image - query_image).mean(1,True)
                
                projective_loss += photo_loss.mean()

        projective_loss /= (self.args.num_scales * (self.args.seq_length - 1))
        total_loss = (direct_loss + projective_loss)/2.0
        return total_loss




