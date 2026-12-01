# MMIC-EndoDepth

## MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction

**MICCAI 2026**

**Authors:** Ziang Xu*, Jialu Wang*, and Bing Wang

The Chinese University of Hong Kong  
University of Oxford  
The Hong Kong Polytechnic University

\* Equal contribution.

**Paper:** [MICCAI 2026 Official Publication](https://papers.miccai.org/miccai-2026/0663-Paper3564.html)

**Code Implementation:** The implementation of the proposed MMIC-EndoDepth framework in this repository was independently developed by **Jialu Wang**.

## 1. Introduction

This repository provides the implementation of our MICCAI 2026 paper, **MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction**.

Accurate and robust monocular depth estimation is essential for surgical navigation, 3D reconstruction, and augmented reality applications. However, dynamic illumination, specular reflections, and interreflections in endoscopic scenes severely violate the brightness constancy assumption underlying conventional self-supervised depth estimation methods.

To address this challenge, we propose **MMIC-EndoDepth**, a self-supervised framework centered on Multi-Mechanism Illumination Correction.

Our approach explicitly decomposes complex photometric distortions into three physically grounded components and employs a spatially adaptive Mixture-of-Experts (MoE) architecture to dynamically select and combine appropriate correction strategies.

## 2. Main Contributions

- **Multi-Mechanism Illumination Correction:** An interpretable illumination correction framework that explicitly models pixel-level specular highlights, patch-level exposure variations, and depth-dependent lighting attenuation.

- **Spatially Adaptive Mixture-of-Experts:** A learnable gating mechanism that dynamically combines complementary illumination correction experts at different spatial locations and pyramid scales.

- **Physically Guided Depth Estimation:** A depth-aware correction mechanism that incorporates the relationship between camera-to-tissue distance and illumination intensity.

- **Stable Self-Supervised Learning:** Entropy regularization, load-balancing constraints, and a warmup strategy to encourage effective expert utilization.

- **Zero Additional Inference Overhead:** The illumination correction module is used exclusively during training. Only the depth estimation network is required during inference.

- **Strong Cross-Dataset Generalization:** Extensive experiments on SimCol and unseen C3VD demonstrate improved depth estimation accuracy and robustness.

## 3. Methodology

### 3.1 Self-Supervised Depth and Pose Estimation

The framework consists of three major components:

- Depth estimation network
- Camera pose estimation network
- Illumination-Aware Photometric Correction (IAPC) module

During training, adjacent video frames are used for geometric view reconstruction based on predicted depth and relative camera pose.

The IAPC module corrects illumination-induced appearance discrepancies before computing the photometric reconstruction loss, providing more reliable supervision for depth and pose estimation.

During inference, only the depth estimation network is retained.

### 3.2 Illumination-Aware Photometric Correction (IAPC)

The IAPC module consists of three complementary illumination correction experts.

#### Pixel Expert

Models localized, high-frequency photometric distortions, particularly specular highlights and rapidly varying reflections.

A convolutional network predicts pixel-wise affine illumination correction parameters.

#### Patch Expert

Models spatially smooth illumination variations, including exposure changes and low-frequency shadows.

Average pooling and upsampling are employed to enforce spatial consistency within local regions.

#### Depth-bin Expert

Models distance-dependent illumination variations using predicted depth as a physical cue.

Learnable depth-bin centers and soft assignments enable continuous illumination correction across different depth regions.

#### Spatially Adaptive Expert Fusion

A learnable gating network predicts spatially varying weights for the three experts.

Rather than directly combining corrected images, our method performs expert fusion in the affine parameter space, improving stability and interpretability.

The corrected image is formulated as:

$$
\hat{I}_t(u)=\operatorname{clamp}
\left(I_{t'}^{\mathrm{warp}}(u)C(u)+B(u),0,1\right)
$$

where:

- $I_{t'}^{\mathrm{warp}}$ denotes the geometrically reconstructed source image.
- $C(u)$ denotes the spatially adaptive illumination scaling parameter.
- $B(u)$ denotes the spatially adaptive illumination shifting parameter.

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

### 3.3 Training Strategy

The entire framework is jointly optimized using:

- Photometric reconstruction loss
- Structural similarity (SSIM) loss
- Edge-aware depth smoothness loss
- Expert entropy regularization
- Expert load-balancing regularization

A linear warmup strategy is employed for the MoE auxiliary loss to improve training stability and prevent expert collapse.

## 4. Experimental Results

### 4.1 Depth Estimation

Quantitative comparison with representative state-of-the-art methods.

| Dataset | Method | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | RMSE log ↓ |
|---|---|---:|---:|---:|---:|
| SimCol I/II | Monodepth2 | 0.133 | 0.169 | 0.614 | 0.171 |
| SimCol I/II | Lite-Mono | 0.115 | 0.142 | 0.557 | 0.152 |
| SimCol I/II | AF-SFMLearner | 0.116 | 0.143 | 0.561 | 0.153 |
| SimCol I/II | EndoDAC | 0.095 | 0.105 | 0.514 | 0.125 |
| SimCol I/II | **MMIC-EndoDepth (Ours)** | **0.086** | **0.088** | **0.389** | **0.103** |
| SimCol III | EndoDAC | 0.082 | 0.075 | 0.489 | 0.107 |
| SimCol III | **MMIC-EndoDepth (Ours)** | **0.057** | **0.028** | **0.366** | **0.086** |
| C3VD | EndoDAC | 0.207 | 2.472 | 7.385 | 0.247 |
| C3VD | **MMIC-EndoDepth (Ours)** | **0.101** | **1.877** | **5.931** | **0.117** |

Compared with EndoDAC, MMIC-EndoDepth achieves approximately:

- **24.3% RMSE reduction** on SyntheticColon I/II.
- **25.2% RMSE reduction** on SyntheticColon III.
- **19.7% RMSE reduction** on the unseen C3VD dataset.
- **51.2% Abs Rel reduction** on the unseen C3VD dataset.

RMSE is reported in centimeters for SimCol and millimeters for C3VD. Relative improvements are calculated from the reported table values.

### 4.2 Pose Estimation

| Method | SyntheticColon III (O1) ATE ↓ | C3VD Sigmoid_t1_a ATE ↓ |
|---|---:|---:|
| Lite-Mono | 0.3539 | 0.2108 |
| AF-SFMLearner | 0.3122 | 0.2076 |
| EndoDAC | 0.3218 | 0.2014 |
| **MMIC-EndoDepth (Ours)** | **0.2975** | **0.1901** |

### 4.3 Ablation Study

The following results demonstrate the effectiveness and complementarity of the three illumination correction experts.

| Pixel Expert | Patch Expert | Depth-bin Expert | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ |
|:---:|:---:|:---:|---:|---:|---:|
| - | - | - | 0.115 | 0.142 | 0.557 |
| ✓ | - | - | 0.101 | 0.125 | 0.455 |
| - | ✓ | - | 0.099 | 0.119 | 0.431 |
| - | - | ✓ | 0.108 | 0.131 | 0.474 |
| ✓ | ✓ | - | 0.093 | 0.105 | 0.418 |
| - | ✓ | ✓ | 0.098 | 0.107 | 0.425 |
| ✓ | - | ✓ | 0.099 | 0.118 | 0.439 |
| ✓ | ✓ | ✓ | **0.086** | **0.088** | **0.389** |

The complete framework achieves approximately **30.2% RMSE reduction** compared with the baseline without illumination correction.

## 5. Getting Started

### 5.1 Clone the Repository

```bash
git clone https://github.com/jialuwang123321/endo_miccai_20260115.git
cd endo_miccai_20260115
```

### 5.2 Environment

The framework is implemented using PyTorch and was trained on NVIDIA A100 GPUs.

Please configure a CUDA-compatible PyTorch environment and install the dependencies required by the training scripts.

### 5.3 Dataset Preparation

We conduct experiments on two publicly available endoscopic datasets.

**SimCol**

- 33 synthetic colon scenes.
- 37,833 RGB frames with corresponding depth maps and camera poses.
- SyntheticColon I and II are used for training, validation, and in-domain testing.
- SyntheticColon III is reserved for held-out evaluation.

**C3VD**

- 22 colonoscopy phantom video sequences.
- 10,015 frames with corresponding reference depth maps.
- Used exclusively for cross-dataset evaluation.
- No C3VD samples are used during training or validation.

Please prepare the datasets according to the corresponding dataset loaders and split configurations.

## 6. Training

An example training command is provided below:

```bash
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
```

Replace the dataset path with your local dataset directory.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Weight Decay | 1e-4 |
| Training Epochs | 30 |
| Batch Size | 12 |
| Number of Experts | 3 |
| Number of Depth Bins | 3 |
| Base Patch Size | 8 |
| Smoothness Loss Weight | 0.001 |
| MoE Auxiliary Loss Weight | 0.01 |
| MoE Warmup Steps | 2000 |

## 7. Inference and Evaluation

During inference, MMIC-EndoDepth requires only the trained depth estimation network.

The IAPC module, expert networks, and gating mechanism are not required, introducing no additional inference overhead.

The following scripts are provided for inference and evaluation:

- `test_simple.py`: Monocular depth inference.
- `evaluate_depth.py`: Quantitative depth evaluation.
- `export_gt_depth.py`: Ground-truth depth preparation.

Please refer to `options.py` and the corresponding scripts for supported arguments and checkpoint configurations.

## 8. Repository Structure

```text
endo_miccai_20260115/
├── datasets/                 # Dataset loaders
├── networks/                 # Network implementations
├── splits/                   # Dataset split configurations
├── lite-mono-pretrain-code/   # Backbone pretraining
├── train.py                  # Training entry point
├── trainer.py                # Training pipeline
├── options.py                # Configuration arguments
├── layers.py                 # Network and geometry utilities
├── evaluate_depth.py         # Depth evaluation
├── export_gt_depth.py        # Ground-truth depth preparation
├── test_simple.py            # Depth inference
└── README.md
```

## 9. Code Implementation and Contribution

The implementation of the proposed MMIC-EndoDepth framework presented in this repository was independently developed by **Jialu Wang**.

The implementation includes the proposed multi-mechanism illumination correction module, the spatially adaptive mixture-of-experts architecture, and their integration into the self-supervised depth estimation framework.

This statement specifically acknowledges the independent code implementation of the proposed method and does not alter the authorship or equal-contribution designation of the published paper. Third-party components remain attributed to their respective authors.

## 10. Citation

If you find our work useful in your research, please cite our MICCAI 2026 paper:

```bibtex
@inproceedings{xu2026mmicendodepth,
    title     = {MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction},
    author    = {Xu, Ziang and Wang, Jialu and Wang, Bing},
    booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
    year      = {2026},
    url       = {https://papers.miccai.org/miccai-2026/0663-Paper3564.html}
}
```

## 11. Acknowledgements

We acknowledge the authors of Lite-Mono, Monodepth2, SimCol, and C3VD for their valuable contributions to the research community.

## 12. License

Please refer to the license file in this repository for licensing information.

This project is intended for research purposes.
