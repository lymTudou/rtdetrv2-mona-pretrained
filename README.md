# RTDETRv2 with Pretrained ResNet-18 and MONA Adapters

<thinking>
I'm creating a comprehensive README for the GitHub repository. I should include:
1. Project overview
2. Key features
3. Model architecture
4. Results
5. File structure
6. Usage instructions
7. References

I'll keep it concise but informative, following the rules about outputting content in segments.
</thinking>

This repository contains the implementation and research paper for **RTDETRv2 with ImageNet Pretrained ResNet-18 and MONA (Multi-cognitive Visual Adapter) for Parameter-Efficient Fine-Tuning**.

## Overview

This project explores parameter-efficient fine-tuning of RT-DETR object detection models using:
- **ImageNet-1K pretrained ResNet-18 backbone** for transfer learning
- **MONA adapters** for efficient task adaptation with gated residual connections
- Training and evaluation on **PASCAL VOC dataset**

## Key Features

### 1. ImageNet Pretrained Initialization
- Leverages ImageNet-1K pretrained ResNet-18 weights
- Provides strong visual priors for faster convergence
- Reduces overfitting on small-scale datasets

### 2. MONA (Multi-cognitive Visual Adapter)
- **Gated Residual Mechanism**: γ and γx parameters for stable fine-tuning
- **Bottleneck Structure**: Reduce → Transform → Expand for parameter efficiency
- **Multi-scale Processing**: 3×3, 5×5, 7×7 depthwise convolutions in MonaOp2d
- **BatchNorm2d**: Compatible with ResNet-style architectures

### 3. Training Strategy
- 72 epochs on PASCAL VOC
- AdamW optimizer with learning rate 0.0001
- Mixed precision training (AMP)
- No cosine annealing (fixed LR schedule)
- RandAugment data augmentation

## Results

| Metric | Value |
|--------|-------|
| Precision | 80.35% |
| Recall | 73.16% |
| mAP50 | 77.99% |
| mAP50-95 | 57.24% |

## Repository Structure

```
rtdetrv2-mona-pretrained/
├── configs/
│   └── rtdetrv2-torchvision-r18-mona.yaml    # Model configuration
├── modules/
│   └── mona.py                                # MONA implementation
├── results/
│   ├── training_config.yaml                   # Training hyperparameters
│   └── results_summary.md                     # Performance metrics
├── paper/
│   └── [Paper Document].docx                  # Research paper (Chinese)
└── README.md
```

## Model Architecture

The model consists of three main components:

1. **Backbone**: TorchVision ResNet-18 with ImageNet pretrained weights
2. **MONA Adapters**: Inserted at P3, P4, P5 feature levels
3. **RT-DETR Head**: Transformer-based detection head with FPN/PAN

### MONA Adapter Details

```python
# Gated input
y = γx ⊙ x + γ ⊙ Adapter(x)

# Bottleneck processing
z = Reduce(x)           # 1×1 conv
z' = MonaOp2d(z)        # Multi-scale depthwise conv
z'' = GELU(z')
output = Expand(z'')    # 1×1 conv
```

## Usage

### Model Configuration

See `configs/rtdetrv2-torchvision-r18-mona.yaml` for the complete model definition.

### MONA Module

```python
from modules.mona import Mona2dBN, MonaOp2d

# Create MONA adapter
mona = Mona2dBN(
    c1=256,           # Input channels
    c2=256,           # Output channels
    hidden_dim=64,    # Bottleneck dimension
    gamma_init=1e-4,  # Initial gamma value
    gammax_init=1.0   # Initial gammax value
)

# Forward pass
output = mona(input_features)
```

## References

1. **DETR**: Carion et al., "End-to-end object detection with transformers", ECCV 2020
2. **RT-DETR**: Zhao et al., "DETRs beat YOLOs on real-time object detection", CVPR 2024
3. **ResNet**: He et al., "Deep residual learning for image recognition", CVPR 2016
4. **MONA**: Yin et al., "Mona: 5%>100%: Breaking Performance Shackles of Full Fine-Tuning on Visual Recognition Tasks", arXiv:2408.08345

## Citation

If you find this work useful, please cite our paper (see `paper/` directory for the full document).

## License

This project is for research purposes. Please refer to the original Ultralytics AGPL-3.0 License for the base RT-DETR implementation.
