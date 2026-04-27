"""
ASCG (Adaptive Spatial-Channel Gate)

Dynamically modulates feature responses across both spatial and channel
dimensions. Combines channel attention (squeeze-and-excitation style)
with spatial attention to produce adaptive gating weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel attention via squeeze-and-excitation with reduction ratio."""
    
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        mid_channels = max(channels // reduction_ratio, 16)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, 1, bias=False),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input features
        Returns:
            attn: (B, C, 1, 1) channel attention weights
        """
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attn = torch.sigmoid(avg_out + max_out)
        return attn


class SpatialAttention(nn.Module):
    """Spatial attention using channel statistics."""
    
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input features
        Returns:
            attn: (B, 1, H, W) spatial attention weights
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attn = torch.sigmoid(self.conv(concat))
        return attn


class AdaptiveGate(nn.Module):
    """Learnable gate that adaptively combines channel and spatial attention."""
    
    def __init__(self, channels):
        super().__init__()
        # Content-aware gate parameter
        self.gate_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )
    
    def forward(self, x, channel_attn, spatial_attn):
        """
        Args:
            x: (B, C, H, W) input features
            channel_attn: (B, C, 1, 1) channel attention
            spatial_attn: (B, 1, H, W) spatial attention
        Returns:
            out: (B, C, H, W) gated features
        """
        # Content-dependent mixing weight
        gate = self.gate_conv(x)  # (B, C, 1, 1)
        
        # Weighted combination of channel and spatial attention
        combined_attn = gate * channel_attn + (1 - gate) * spatial_attn
        
        return x * combined_attn


class AdaptiveSpatialChannelGate(nn.Module):
    """ASCG: Adaptive Spatial-Channel Gate.
    
    Combines channel attention and spatial attention with a content-dependent
    adaptive gate to dynamically modulate feature responses.
    
    Args:
        in_channels (int): Number of input channels. Default: 256.
        reduction_ratio (int): Channel reduction ratio for SE block. Default: 4.
        spatial_kernel (int): Kernel size for spatial attention. Default: 7.
    """
    
    def __init__(self, in_channels=256, reduction_ratio=4, spatial_kernel=7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attn = SpatialAttention(spatial_kernel)
        self.adaptive_gate = AdaptiveGate(in_channels)
        
        # Post-gate refinement
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            out: (B, C, H, W) adaptively gated feature map
        """
        residual = x
        
        # Compute attention weights
        ca = self.channel_attn(x)   # (B, C, 1, 1)
        sa = self.spatial_attn(x)   # (B, 1, H, W)
        
        # Adaptive gating
        gated = self.adaptive_gate(x, ca, sa)
        
        # Post-gate refinement
        refined = self.refine(gated)
        
        # Residual connection
        out = residual + refined
        
        return out
