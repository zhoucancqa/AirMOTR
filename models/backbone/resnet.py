"""
ResNet-50 Backbone with SS2D integration.

Builds a standard ResNet-50 and wraps it with SS2DBackbone
to insert SS2D blocks after each residual stage.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from .ss2d import SS2DBackbone


def build_resnet50_ss2d(ss2d_config, pretrained=True, frozen_stages=1):
    """Build ResNet-50 backbone with SS2D blocks.
    
    Args:
        ss2d_config (dict): SS2D configuration parameters.
        pretrained (bool): Whether to load ImageNet pre-trained weights.
        frozen_stages (int): Number of stages to freeze (0-4). Default: 1.
    
    Returns:
        SS2DBackbone: ResNet-50 with SS2D blocks inserted after each stage.
    """
    # Load standard ResNet-50
    resnet = models.resnet50(
        weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    )
    
    # Freeze early stages for stable fine-tuning
    if frozen_stages >= 0:
        for param in resnet.conv1.parameters():
            param.requires_grad = False
        for param in resnet.bn1.parameters():
            param.requires_grad = False
    
    frozen_layers = [resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4]
    for i in range(min(frozen_stages, 4)):
        for param in frozen_layers[i].parameters():
            param.requires_grad = False
    
    # Wrap with SS2D blocks
    backbone = SS2DBackbone(resnet, ss2d_config)
    
    return backbone


def get_backbone_output_channels():
    """Return output channel dimensions for each ResNet-50 stage."""
    return [256, 512, 1024, 2048]
