# Training Results Summary

## Final Performance (Epoch 72)

| Metric | Value |
|--------|-------|
| Precision | 80.35% |
| Recall | 73.16% |
| mAP50 | 77.99% |
| mAP50-95 | 57.24% |

## Training Configuration

- **Model**: RTDETRv2 + ResNet-18 (ImageNet Pretrained) + MONA Adapters
- **Dataset**: PASCAL VOC
- **Epochs**: 72
- **Batch Size**: 24
- **Image Size**: 640x640
- **Optimizer**: AdamW
- **Learning Rate**: 0.0001
- **Weight Decay**: 0.0001
- **Mixed Precision**: Enabled (AMP)
- **Cosine LR**: Disabled
- **Data Augmentation**: RandAugment (no Mosaic/Mixup)

## Key Features

1. **ImageNet Pretrained Backbone**: ResNet-18 initialized with ImageNet-1K pretrained weights
2. **MONA Adapters**: Parameter-efficient fine-tuning with gated residual connections
3. **Multi-scale Processing**: 3x3, 5x5, 7x7 depthwise convolutions in MonaOp2d
