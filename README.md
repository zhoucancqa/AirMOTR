# AirMOTR: Real-Time Pedestrian Detection and Multi-Object Tracking in Complex Airport Scenes

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Access-blue)](https://doi.org/10.1109/ACCESS.2025.0000000)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

Official implementation of **"Real-Time Pedestrian Detection and Multi-Object Tracking in Complex Airport Scenes via Frequency-Aware and Mamba-Enhanced Representation"** (IEEE Access, 2026).

## Overview

AirMOTR is a unified detection-and-tracking framework tailored for airport-scene pedestrian perception. It features:

- **SS2D Backbone**: Lightweight 2D Selective State Space Model for efficient long-range spatial dependency modeling
- **FIB** (Frequency-aware Interaction Block): Discrete wavelet transform-based frequency domain feature enhancement
- **QCE** (Query-driven Context Extractor): Detection-query guided contextual semantic aggregation
- **ASCG** (Adaptive Spatial-Channel Gate): Dynamic spatial-channel feature modulation
- **Motion Mamba (MM)**: Bidirectional Mamba scanning for accurate inter-frame motion map generation
- **MMLoss** (Motion Margin Loss): Adaptive per-target association boundary adjustment

<p align="center">
  <img src="assets/framework.png" width="90%"/>
</p>

## Architecture

```
Input Frame(s)
    │
    ├── ResNet-50 Backbone + SS2D Blocks
    │       │
    │       ├── FPN (Multi-scale Features)
    │       │       │
    │       │       ├── FIB (Frequency Enhancement)
    │       │       ├── QCE (Context Extraction)
    │       │       └── ASCG (Spatial-Channel Gating)
    │       │
    │       └── Enhanced Features
    │
    ├── Deformable DETR Decoder (Detection Queries)
    │       │
    │       └── Detection Heads (Bbox + Class)
    │
    └── MM-Tracker
            │
            ├── Local Correlation (r=4)
            ├── BiMamba Motion Scanning
            └── MMLoss (Adaptive Margins)
```

## Installation

```bash
conda create -n airmotr python=3.8 -y
conda activate airmotr

pip install -r requirements.txt
```

## Project Structure

```
AirMOTR/
├── configs/
│   └── airmotr_config.yaml        # Training & model configuration
├── models/
│   ├── backbone/
│   │   ├── resnet.py              # ResNet-50 backbone
│   │   └── ss2d.py                # SS2D (Selective Scan 2D) block
│   ├── enhancement/
│   │   ├── fib.py                 # Frequency-aware Interaction Block
│   │   ├── qce.py                 # Query-driven Context Extractor
│   │   └── ascg.py                # Adaptive Spatial-Channel Gate
│   ├── tracker/
│   │   └── motion_mamba.py        # Motion Mamba module + MM-Tracker
│   ├── loss/
│   │   └── mmloss.py              # Motion Margin Loss
│   └── airmotr.py                 # Full AirMOTR model
├── tools/
│   └── inference.py               # Inference demo script
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

### Inference Demo

```bash
python tools/inference.py \
    --config configs/airmotr_config.yaml \
    --input path/to/video.mp4 \
    --output path/to/output/ \
    --device cuda:0
```

## Model Configuration

Key hyperparameters (see `configs/airmotr_config.yaml`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| Object Queries | N=300 | Number of detection queries |
| Decoder Dim | D=256 | Transformer decoder dimension |
| SS2D Directions | 4 | Scan directions (H+V) |
| DWT Level | 1 | Haar wavelet decomposition level |
| ASCG Reduction | r=4 | Channel reduction ratio |
| Correlation Radius | r=4 | Local correlation search radius |
| BiMamba Dim | Cm=64 | Motion feature dimension |
| MMLoss α₀ | 0.5 | Base margin |
| MMLoss β | 0.1 | Motion scaling (learnable) |
| MMLoss δ | 0.5 | Margin clamp |

## Training Strategy

AirMOTR uses a three-stage progressive pre-training strategy:

1. **Stage 1** — CrowdHuman (50 epochs, lr=2e-4 → 2e-6)
2. **Stage 2** — WiderPedestrian (30 epochs, lr=1e-4 → 1e-6)
3. **Stage 3** — AirportPassenger (80 epochs, lr=5e-5 → 5e-7)

## Results

### Detection (AirportPassenger)

| Method | AP (%) | AP₅₀ (%) | AP₇₅ (%) | FPS |
|--------|--------|-----------|-----------|-----|
| AirMOTR | **92.3** | **97.1** | **88.6** | **42.2** |

### Tracking (AirportPassenger)

| Method | MOTA (%) | IDF1 (%) | HOTA (%) | IDS↓ | FPS |
|--------|----------|----------|----------|------|-----|
| AirMOTR | **79.6** | **84.2** | **71.3** | **271** | **41.6** |

## Code & Data Availability

- **Model Architecture Code**: Released in this repository for reproducibility.
- **Pre-trained Weights**: Due to institutional data governance policies of the civil aviation security project (Chongqing Airport Group Co., Ltd. and Nanjing Lukou International Airport Technology Co., Ltd.), pre-trained weights cannot be publicly distributed.
- **AirportPassenger Dataset**: Subject to airport security data governance policies and cannot be publicly released. The dataset construction methodology is described in the paper and in [Zhou et al., IEEE Access 2026]. Researchers may contact the corresponding author for potential collaborative access under formal data-sharing agreements.
- **Full Training Pipeline**: The complete training pipeline is integrated with proprietary airport surveillance infrastructure and subject to confidentiality agreements. The core training logic and all hyperparameters are fully described in the paper to facilitate independent reimplementation.

## Citation

```bibtex
@article{zhou2026airmotr,
  title={Real-Time Pedestrian Detection and Multi-Object Tracking in Complex Airport Scenes via Frequency-Aware and Mamba-Enhanced Representation},
  author={Zhou, Can and Liu, Kehua and Hu, Kefei and Wang, Hai},
  journal={IEEE Access},
  year={2026},
  publisher={IEEE}
}
```

## Related Work

```bibtex
@article{zhou2026airflow,
  title={AIRFLOW: An End-to-End Spatial-Channel Cross Attention Framework for Real-Time Passenger Detection and Tracking},
  author={Zhou, Can and Wu, Lei and Kan, Zhangxin and Wang, Hai},
  journal={IEEE Access},
  year={2026},
  publisher={IEEE}
}
```

## Contact

For questions or collaboration inquiries, please contact:
- **Corresponding Author**: Kehua Liu (kehualiu@yeah.net)
- **First Author**: Can Zhou (zhoucan@cqa.cn)

## License

This project is released under the [Apache 2.0 License](LICENSE).

## Acknowledgments

This work was supported by research grants from Chongqing Airport Group Co., Ltd. and Nanjing Lukou International Airport Technology Co., Ltd.
