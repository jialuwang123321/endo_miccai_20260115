MMIC-EndoDepth
MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction

Official research repository for our MICCAI 2026 paper.

Ziang Xu*, Jialu Wang*, Bing Wang

The Chinese University of Hong Kong · University of Oxford · The Hong Kong Polytechnic University

* Equal contribution.

Paper (MICCAI 2026): https://papers.miccai.org/miccai-2026/0663-Paper3564.html

Code implementation: The implementation of MMIC-EndoDepth in this repository was independently developed by Jialu Wang. This statement refers to the code implementation of the proposed method, rather than the authorship of the paper or third-party code.
Overview
MMIC-EndoDepth is a self-supervised monocular depth estimation framework designed for endoscopic videos. Conventional photometric supervision is unreliable in endoscopy because camera-dependent lighting, specular reflections and interreflections change the appearance of the same anatomical region across frames.

We introduce an Illumination-Aware Photometric Correction (IAPC) module that separates illumination correction into three complementary mechanisms and adaptively combines them through a spatial mixture of experts (MoE). This improves the supervision available to the depth and pose networks without requiring ground-truth depth during training.
Highlights
- Pixel Expert: models localized specular highlights and high-frequency illumination changes.
- Patch Expert: captures spatially smooth exposure variations and shadows.
- Depth-bin Expert: uses predicted depth to guide distance-dependent illumination compensation through learnable depth centers and soft assignments.
- Spatially adaptive MoE: combines the experts' affine correction parameters at each pixel and pyramid scale.
- Training-only correction: only the depth network is required for monocular depth inference, introducing no additional inference overhead from IAPC.
- Cross-dataset generalization: evaluated on SimCol and unseen C3VD phantom data.
Method
During training, the source frame is warped into the target view using predicted depth and relative camera pose. IAPC corrects the reconstructed appearance before photometric loss computation. At pyramid scales $s\in{0,1,2,3}$, the correction is

\(\hat I_t(u)=\operatorname{clamp}(I_{t'}^{\mathrm{warp}}(u)C_s(u)+B_s(u),0,1).\)

The spatial gate combines three expert predictions in parameter space:

\(B_s(u)=\sum_{j=1}^3g_s^j(u)B_s^{(j)}(u),\qquad C_s(u)=\sum_{j=1}^3g_s^j(u)C_s^{(j)}(u).\)

The gate weights are nonnegative and sum to one. The Patch Expert uses average pooling and upsampling, with base patch size 8. The Depth-bin Expert uses three learnable depth centers by default. Entropy and load-balancing regularization, together with a linear warmup, encourage effective expert utilization.
Experimental Results
Selected depth estimation results from Table 1 of the paper. Lower is better for error metrics; higher is better for accuracy.
Dataset	Method	Abs Rel ↓	Sq Rel ↓	RMSE ↓	RMSE log ↓	δ < 1.25 ↑	δ < 1.25² ↑	δ < 1.25³ ↑
SimCol I/II	Lite-mono	0.115	0.142	0.557	0.152	0.895	0.968	0.978
SimCol I/II	EndoDAC	0.095	0.105	0.514	0.125	0.935	0.982	0.990
SimCol I/II	Ours	0.086	0.088	0.389	0.103	0.960	0.989	0.995
SimCol III	EndoDAC	0.082	0.075	0.489	0.107	0.942	0.980	0.991
SimCol III	Ours	0.057	0.028	0.366	0.086	0.967	0.988	0.998
C3VD	EndoDAC	0.207	2.472	7.385	0.247	0.655	0.873	0.940
C3VD	Ours	0.101	1.877	5.931	0.117	0.701	0.915	0.979


Compared with EndoDAC, RMSE decreases by approximately 24.3%, 25.2%, and 19.7% on SimCol I/II, SimCol III, and C3VD respectively, calculated from the displayed table values. RMSE is reported in centimeters for SimCol and millimeters for C3VD.
Ablation Study
Pixel	Patch	Depth-bin	Abs Rel ↓	RMSE ↓
—	—	—	0.115	0.557
✓	—	—	0.101	0.455
—	✓	—	0.099	0.431
—	—	✓	0.108	0.474
✓	✓	—	0.093	0.418
—	✓	✓	0.098	0.425
✓	—	✓	0.099	0.439
✓	✓	✓	0.086	0.389


Getting Started
Clone the repository
git clone https://github.com/jialuwang123321/endo_miccai_20260115.git
cd endo_miccai_20260115
Environment
The implementation uses PyTorch and was trained on NVIDIA A100 GPUs. Install a CUDA-compatible PyTorch environment and inspect the dependencies imported by the training scripts. Exact package versions are not specified here.
Datasets
- SimCol: 33 synthetic colon scenes and 37,833 RGB frames with depth and camera poses. SyntheticColon I/II are used for training, validation and in-domain testing; SyntheticColon III is held out.
- C3VD: 22 phantom sequences and 10,015 frames with reference depth. Used exclusively for out-of-sample evaluation.
Prepare the datasets according to the loaders in datasets/ and the protocols in splits/. Set the dataset path to your local installation.
Training
The following command is adapted from the existing repository README (replace the dataset path as needed):
python train.py \
  --data_path /path/to/SyntheticColon_I \
  --model_name endo_all_test_pose \
  --png --split endo --dataset endo \
  --height 480 --width 480 \
  --num_epochs 30 --batch_size 12 \
  --lr 0.0001 5e-6 31 0.0001 1e-5 31 \
  --model lite-mono --use_nit
Paper training settings:
Parameter	Value
Optimizer	AdamW
Weight decay	1e-4
Epochs	30
Batch size	12
Smoothness loss weight	0.001
MoE auxiliary loss weight	0.01
MoE warmup	2,000 steps
Depth bins	3


Inference and Evaluation
Use test_simple.py for inference and evaluate_depth.py for depth evaluation. Consult options.py and the respective scripts for checkpoint paths and supported arguments. During inference, only the trained depth network is required.
Repository Structure
endo_miccai_20260115/
├── datasets/                 # Dataset loaders
├── networks/                 # Network implementations
├── splits/                   # Dataset splits
├── lite-mono-pretrain-code/    # Backbone pretraining code
├── img/                      # Image assets
├── train.py                  # Training entry point
├── trainer.py                # Training pipeline
├── options.py                # Configuration arguments
├── layers.py                 # Network and geometry utilities
├── evaluate_depth.py         # Depth evaluation
├── export_gt_depth.py        # Ground-truth depth export
├── test_simple.py            # Inference script
└── README.md
Citation
If you find our work useful, please cite:
@InProceedings{XuZia_MMICEndoDepth_MICCAI2026,
  author    = {Xu, Ziang and Wang, Jialu and Wang, Bing},
  title     = {MMIC-EndoDepth: Self-Supervised Endoscopic Depth Estimation with Multi-Mechanism Illumination Correction},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 16892},
  month     = {September}
}
License and Scope
This repository is distributed under the MIT license; see the license file. This work is intended for research. Evaluation on synthetic and phantom datasets does not establish clinical validity.
Acknowledgements
We thank the authors of Lite-Mono, Monodepth2, SimCol and C3VD for their contributions to the research community.
