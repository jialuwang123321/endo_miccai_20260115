# MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction

**MICCAI 2026**

**Authors:** Ziang Xu\*, Jialu Wang\*, and Bing Wang

- Ziang Xu — The Chinese University of Hong Kong
- Jialu Wang — University of Oxford
- Bing Wang — The Hong Kong Polytechnic University

\* Equal contribution.

**Paper:** [MICCAI 2026 Official Publication](https://papers.miccai.org/miccai-2026/0663-Paper3564.html)

## 1. Introduction

This repository provides the implementation of our MICCAI 2026 paper, **MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction**.

Accurate and robust monocular depth estimation is essential for surgical navigation, 3D reconstruction, and augmented reality applications. However, dynamic illumination, specular reflections, and interreflections in endoscopic scenes severely violate the brightness constancy assumption underlying conventional self-supervised depth estimation methods.

To address this fundamental challenge, we propose **MMIC-EndoDepth**, a self-supervised framework centered on Multi-Mechanism Illumination Correction.

Our approach explicitly decomposes complex photometric distortions into three physically grounded components and employs a spatially adaptive Mixture-of-Experts (MoE) architecture to dynamically select and combine appropriate illumination correction strategies.

Extensive experiments on SimCol and C3VD demonstrate improved depth estimation accuracy, robustness to illumination variations, and strong cross-dataset generalization.

## 2. Main Contributions

- **Multi-Mechanism Illumination Correction:** An interpretable illumination correction framework that explicitly models pixel-level specular highlights, patch-level exposure variations, and depth-dependent lighting attenuation.

- **Spatially Adaptive Mixture-of-Experts:** A learnable gating mechanism that dynamically combines complementary illumination correction experts at different spatial locations and pyramid scales.

- **Physically Guided Depth Estimation:** A depth-aware correction mechanism that incorporates the relationship between camera-to-tissue distance and illumination intensity.

- **Stable Self-Supervised Learning:** Entropy regularization, load-balancing constraints, and a warmup strategy to encourage effective expert utilization and prevent expert collapse.

- **Zero Additional Inference Overhead:** The illumination correction module is used exclusively during training. Only the depth estimation network is required during inference.

- **Strong Cross-Dataset Generalization:** Extensive experiments on SimCol and unseen C3VD demonstrate improved depth estimation accuracy compared with existing self-supervised approaches.

## 3. Methodology

### 3.1 Self-Supervised Depth and Pose Estimation

The proposed framework consists of three major components:

- Depth estimation network.
- Camera pose estimation network.
- Illumination-Aware Photometric Correction (IAPC) module.

During training, adjacent video frames are used for geometric view reconstruction based on predicted depth and relative camera pose.

The IAPC module corrects illumination-induced appearance discrepancies before computing the photometric reconstruction loss, providing more reliable supervision for depth and pose estimation.

During inference, only the depth estimation network is retained, enabling efficient monocular depth prediction without additional computational overhead from illumination correction.

### 3.2 Illumination-Aware Photometric Correction (IAPC)

The IAPC module consists of three complementary illumination correction experts operating at four pyramid scales.

#### Pixel Expert

The Pixel Expert models localized, high-frequency photometric distortions, particularly specular highlights and rapidly varying reflections.

A convolutional network predicts pixel-wise affine illumination correction parameters, allowing fine-grained compensation for spatially varying photometric inconsistencies.

#### Patch Expert

The Patch Expert models spatially smooth illumination variations, including exposure changes and low-frequency shadows.

Average pooling and upsampling are employed to enforce spatial consistency within local regions, reducing noisy and unstable pixel-wise corrections.

The base patch size is set to 8 and adjusted according to the corresponding pyramid scale.

#### Depth-bin Expert

The Depth-bin Expert models distance-dependent illumination variations using predicted depth as a physical cue.

In endoscopic scenes, regions closer to the camera tend to receive stronger illumination, while distant regions tend to appear darker.

Learnable depth-bin centers and soft assignments enable continuous illumination correction across different depth regions.

By default, three depth bins are employed to represent near, intermediate, and far regions. Image-dependent affine correction templates are dynamically generated and combined according to the predicted depth of each pixel.

#### Spatially Adaptive Expert Fusion

A learnable gating network predicts spatially varying weights for the three experts.

Rather than directly combining corrected images, our method performs expert fusion in the affine parameter space, improving stability and interpretability.

The corrected image is formulated as:

$$
\hat{I}_t(u)=\operatorname{clamp}(I_{t'}^{\mathrm{warp}}(u)C(u)+B(u),0,1)
$$

where:

- `I_warp` denotes the geometrically reconstructed source image.
- `C(u)` denotes the spatially adaptive illumination scaling parameter.
- `B(u)` denotes the spatially adaptive illumination shifting parameter.
- `u` denotes the pixel coordinates.

The final correction parameters are obtained through weighted expert fusion:

$$
B(u)=\sum_{j=1}^{3}g_j(u)B_j(u)
$$

$$
C(u)=\sum_{j=1}^{3}g_j(u)C_j(u)
$$

The expert weights satisfy:

$$
g_j(u)\geq 0,\qquad \sum_{j=1}^{3}g_j(u)=1
$$

This design allows the model to adaptively select and combine appropriate illumination correction mechanisms according to local image characteristics.

### 3.3 Training Strategy

The entire framework is jointly optimized using:

- Photometric reconstruction loss based on L1 and structural similarity (SSIM).
- Edge-aware depth smoothness loss.
- Expert entropy regularization.
- Expert load-balancing regularization.

The entropy regularizer encourages effective exploration of different experts, while the load-balancing regularizer promotes balanced expert utilization.

A linear warmup strategy is employed for the MoE auxiliary loss to improve training stability and prevent expert collapse.

## 4. Experimental Results

### 4.1 Depth Estimation

Quantitative comparison with representative state-of-the-art methods on SimCol and unseen C3VD.

#### SyntheticColon I/II

| Method | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | RMSE log ↓ |
| --- | ---: | ---: | ---: | ---: |
| Monodepth2 | 0.133 | 0.169 | 0.614 | 0.171 |
| Lite-Mono | 0.115 | 0.142 | 0.557 | 0.152 |
| MonoDiffusion | 0.118 | 0.145 | 0.565 | 0.155 |
| Depth Pro | 0.142 | 0.182 | 0.640 | 0.185 |
| Depth Anything V2 | 0.135 | 0.172 | 0.627 | 0.173 |
| Endo-SFMLearner | 0.125 | 0.158 | 0.590 | 0.165 |
| AF-SFMLearner | 0.116 | 0.143 | 0.561 | 0.153 |
| EndoDAC | 0.095 | 0.105 | 0.514 | 0.125 |
| **MMIC-EndoDepth (Ours)** | **0.086** | **0.088** | **0.389** | **0.103** |

#### SyntheticColon III

| Method | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | RMSE log ↓ |
| --- | ---: | ---: | ---: | ---: |
| Monodepth2 | 0.119 | 0.137 | 0.533 | 0.151 |
| Lite-Mono | 0.107 | 0.120 | 0.507 | 0.134 |
| MonoDiffusion | 0.111 | 0.129 | 0.513 | 0.139 |
| Depth Pro | 0.132 | 0.154 | 0.545 | 0.165 |
| Depth Anything V2 | 0.130 | 0.151 | 0.539 | 0.162 |
| Endo-SFMLearner | 0.113 | 0.126 | 0.520 | 0.141 |
| AF-SFMLearner | 0.099 | 0.094 | 0.504 | 0.128 |
| EndoDAC | 0.082 | 0.075 | 0.489 | 0.107 |
| **MMIC-EndoDepth (Ours)** | **0.057** | **0.028** | **0.366** | **0.086** |

#### C3VD (Unseen Dataset)

| Method | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | RMSE log ↓ |
| --- | ---: | ---: | ---: | ---: |
| Monodepth2 | 0.377 | 4.195 | 13.640 | 0.446 |
| Lite-Mono | 0.299 | 3.572 | 9.845 | 0.327 |
| MonoDiffusion | 0.315 | 3.685 | 9.992 | 0.338 |
| Depth Pro | 0.379 | 4.217 | 13.006 | 0.429 |
| Depth Anything V2 | 0.360 | 3.951 | 12.418 | 0.421 |
| Endo-SFMLearner | 0.275 | 3.089 | 8.549 | 0.295 |
| AF-SFMLearner | 0.241 | 2.830 | 8.278 | 0.271 |
| EndoDAC | 0.207 | 2.472 | 7.385 | 0.247 |
| **MMIC-EndoDepth (Ours)** | **0.101** | **1.877** | **5.931** | **0.117** |

#### Performance Improvements

Compared with EndoDAC, MMIC-EndoDepth achieves the following relative improvements:

| Dataset | EndoDAC RMSE | Ours RMSE | RMSE Reduction |
| --- | ---: | ---: | ---: |
| SyntheticColon I/II | 0.514 | 0.389 | **24.3%** |
| SyntheticColon III | 0.489 | 0.366 | **25.2%** |
| C3VD | 7.385 | 5.931 | **19.7%** |

On the unseen C3VD dataset, MMIC-EndoDepth also achieves a **51.2% reduction in absolute relative error** compared with EndoDAC.

RMSE is reported in centimeters for SimCol and millimeters for C3VD. Relative improvements are calculated from the numerical results reported in Table 1 of the paper.

### 4.2 Depth Estimation Accuracy

| Dataset | Method | δ &lt; 1.25 ↑ | δ &lt; 1.25² ↑ | δ &lt; 1.25³ ↑ |
| --- | --- | ---: | ---: | ---: |
| SimCol I/II | EndoDAC | 0.935 | 0.982 | 0.990 |
| SimCol I/II | **MMIC-EndoDepth (Ours)** | **0.960** | **0.989** | **0.995** |
| SimCol III | EndoDAC | 0.942 | 0.980 | 0.991 |
| SimCol III | **MMIC-EndoDepth (Ours)** | **0.967** | **0.988** | **0.998** |
| C3VD | EndoDAC | 0.655 | 0.873 | 0.940 |
| C3VD | **MMIC-EndoDepth (Ours)** | **0.701** | **0.915** | **0.979** |

### 4.3 Pose Estimation

Quantitative pose estimation results evaluated using Absolute Trajectory Error (ATE).

| Method | SyntheticColon III (O1) ATE ↓ | C3VD Sigmoid_t1_a ATE ↓ |
| --- | ---: | ---: |
| Lite-Mono | 0.3539 | 0.2108 |
| AF-SFMLearner | 0.3122 | 0.2076 |
| EndoDAC | 0.3218 | 0.2014 |
| **MMIC-EndoDepth (Ours)** | **0.2975** | **0.1901** |

### 4.4 Ablation Study

The following results demonstrate the effectiveness and complementarity of the three illumination correction experts on the SimCol SyntheticColon I/II split.

| Pixel Expert | Patch Expert | Depth-bin Expert | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | RMSE log ↓ |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| No | No | No | 0.115 | 0.142 | 0.557 | 0.152 |
| Yes | No | No | 0.101 | 0.125 | 0.455 | 0.137 |
| No | Yes | No | 0.099 | 0.119 | 0.431 | 0.130 |
| No | No | Yes | 0.108 | 0.131 | 0.474 | 0.139 |
| Yes | Yes | No | 0.093 | 0.105 | 0.418 | 0.117 |
| No | Yes | Yes | 0.098 | 0.107 | 0.425 | 0.122 |
| Yes | No | Yes | 0.099 | 0.118 | 0.439 | 0.132 |
| Yes | Yes | Yes | **0.086** | **0.088** | **0.389** | **0.103** |

The complete framework achieves approximately **30.2% RMSE reduction** compared with the baseline without illumination correction.

These results demonstrate that the three experts provide complementary capabilities for addressing different types of photometric distortions in endoscopic scenes.

## 5. Getting Started

### 5.1 Clone the Repository

~~~bash
git clone https://github.com/jialuwang123321/endo_miccai_20260115.git
cd endo_miccai_20260115
~~~

### 5.2 Environment

The framework is implemented using PyTorch and was trained on NVIDIA A100 GPUs.

Please configure a CUDA-compatible PyTorch environment and install the dependencies required by the training and evaluation scripts.

### 5.3 Dataset Preparation

We conduct experiments on two publicly available endoscopic datasets.

#### SimCol

- 33 synthetic colon scenes rendered from real CT scans.
- 37,833 RGB frames with corresponding ground-truth depth maps and camera poses.
- SyntheticColon I and II are used for training, validation, and in-domain testing.
- SyntheticColon III is reserved for held-out evaluation.

#### C3VD

- 22 colonoscopy phantom video sequences.
- 10,015 frames with corresponding reference depth maps.
- Used exclusively for cross-dataset evaluation.
- No C3VD samples are used during training or validation.

Please prepare the datasets according to the corresponding dataset loaders and split configurations.

## 6. Training

### 6.1 Training Command

An example training command is provided below.

~~~bash
python train.py \
    --data_path /path/to/SyntheticColon_I \
    --model_name endo_all_test_pose \
    --png \
    --split endo \
    --dataset endo \
    --height 480 \
    --width 480 \
    --num_epochs 30 \
    --batch_size 12 \
    --lr 0.0001 5e-6 31 0.0001 1e-5 31 \
    --model lite-mono \
    --use_nit
~~~

Replace the dataset path with your local dataset directory.

Please refer to `options.py` and the training scripts for the available configuration arguments.

### 6.2 Training Configuration

| Parameter | Value |
| --- | --- |
| Framework | PyTorch |
| Training Hardware | NVIDIA A100 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Training Epochs | 30 |
| Batch Size | 12 |
| Number of Pyramid Scales | 4 |
| Number of Experts | 3 |
| Number of Depth Bins | 3 |
| Base Patch Size | 8 |
| Smoothness Loss Weight | 0.001 |
| MoE Auxiliary Loss Weight | 0.01 |
| MoE Warmup Steps | 2000 |

## 7. Inference and Evaluation

During inference, MMIC-EndoDepth requires only the trained depth estimation network.

The IAPC module, expert networks, and gating mechanism are exclusively employed during training and are not required during inference.

Consequently, the proposed illumination correction strategy introduces no additional computational overhead to the depth estimation network during inference.

The following scripts are used for inference and evaluation:

- `test_simple.py`: Monocular depth inference.
- `evaluate_depth.py`: Quantitative depth evaluation.
- `export_gt_depth.py`: Ground-truth depth preparation.

Please refer to `options.py` and the corresponding scripts for supported arguments and checkpoint configurations.

## 8. Repository Structure

~~~text
endo_miccai_20260115/
    datasets/                 # Dataset loaders
    networks/                 # Network implementations
    splits/                   # Dataset split configurations
    lite-mono-pretrain-code/   # Backbone pretraining
    train.py                  # Training entry point
    trainer.py                # Training pipeline
    options.py                # Configuration arguments
    layers.py                 # Network and geometry utilities
    evaluate_depth.py         # Depth evaluation
    export_gt_depth.py        # Ground-truth depth preparation
    test_simple.py            # Depth inference
    README.md                 # Project documentation
~~~

## 9. Citation

If you find our work useful in your research, please cite our MICCAI 2026 paper.

~~~bibtex
@inproceedings{xu2026mmicendodepth,
  title = {MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction},
  author = {Xu, Ziang and Wang, Jialu and Wang, Bing},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year = {2026},
  url = {https://papers.miccai.org/miccai-2026/0663-Paper3564.html}
}
~~~

## 10. Acknowledgements

We acknowledge the authors of Lite-Mono, Monodepth2, SimCol, and C3VD for their valuable contributions to the research community.

## 11. License

Please refer to the repository's licensing information, where available.

This project is intended for research purposes.

## 12. Code Implementation

All code implementing the proposed MMIC-EndoDepth method was independently written and developed by **Jialu Wang**.
