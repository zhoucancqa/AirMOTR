"""
FIB (Frequency-aware Interaction Block)

Employs discrete wavelet transform (DWT) with Haar wavelets to decompose
features into low-frequency and high-frequency subbands, then fuses them
via cross-attention to enrich feature representations in the frequency domain.

This module enhances detection under cluttered backgrounds by disentangling
structural (low-freq) and edge/texture (high-freq) components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


class HaarDWT2D(nn.Module):
    """2D Discrete Wavelet Transform using Haar wavelets.
    
    Decomposes input into four subbands:
        - LL (low-low): approximation coefficients
        - LH (low-high): horizontal detail
        - HL (high-low): vertical detail
        - HH (high-high): diagonal detail
    """
    
    def __init__(self):
        super().__init__()
        # Haar wavelet filters
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        
        # Register as buffers (non-trainable)
        self.register_buffer("ll_filter", ll.unsqueeze(0).unsqueeze(0))
        self.register_buffer("lh_filter", lh.unsqueeze(0).unsqueeze(0))
        self.register_buffer("hl_filter", hl.unsqueeze(0).unsqueeze(0))
        self.register_buffer("hh_filter", hh.unsqueeze(0).unsqueeze(0))
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input features
        Returns:
            ll, lh, hl, hh: each (B, C, H/2, W/2) subband features
        """
        B, C, H, W = x.shape
        
        # Expand filters to match channel dimension
        ll_f = self.ll_filter.repeat(C, 1, 1, 1)
        lh_f = self.lh_filter.repeat(C, 1, 1, 1)
        hl_f = self.hl_filter.repeat(C, 1, 1, 1)
        hh_f = self.hh_filter.repeat(C, 1, 1, 1)
        
        # Apply DWT via grouped convolution with stride 2
        ll = F.conv2d(x, ll_f, stride=2, groups=C)
        lh = F.conv2d(x, lh_f, stride=2, groups=C)
        hl = F.conv2d(x, hl_f, stride=2, groups=C)
        hh = F.conv2d(x, hh_f, stride=2, groups=C)
        
        return ll, lh, hl, hh


class HaarIDWT2D(nn.Module):
    """2D Inverse Discrete Wavelet Transform using Haar wavelets."""
    
    def __init__(self):
        super().__init__()
        # Inverse Haar filters (transposed convolution)
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        
        self.register_buffer("ll_filter", ll.unsqueeze(0).unsqueeze(0))
        self.register_buffer("lh_filter", lh.unsqueeze(0).unsqueeze(0))
        self.register_buffer("hl_filter", hl.unsqueeze(0).unsqueeze(0))
        self.register_buffer("hh_filter", hh.unsqueeze(0).unsqueeze(0))
    
    def forward(self, ll, lh, hl, hh):
        """
        Args:
            ll, lh, hl, hh: each (B, C, H/2, W/2) subband features
        Returns:
            x: (B, C, H, W) reconstructed features
        """
        C = ll.shape[1]
        
        ll_f = self.ll_filter.repeat(C, 1, 1, 1)
        lh_f = self.lh_filter.repeat(C, 1, 1, 1)
        hl_f = self.hl_filter.repeat(C, 1, 1, 1)
        hh_f = self.hh_filter.repeat(C, 1, 1, 1)
        
        # Inverse DWT via transposed convolution
        x = (F.conv_transpose2d(ll, ll_f, stride=2, groups=C) +
             F.conv_transpose2d(lh, lh_f, stride=2, groups=C) +
             F.conv_transpose2d(hl, hl_f, stride=2, groups=C) +
             F.conv_transpose2d(hh, hh_f, stride=2, groups=C))
        
        return x


class FrequencyCrossAttention(nn.Module):
    """Cross-attention between low-frequency and high-frequency features."""
    
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self, query, key_value):
        """
        Args:
            query: (B, N, C) query features (e.g., low-freq)
            key_value: (B, M, C) key/value features (e.g., high-freq)
        Returns:
            out: (B, N, C) attended features
        """
        B, N, C = query.shape
        M = key_value.shape[1]
        
        q = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key_value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(key_value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.out_proj(out)
        out = self.proj_drop(out)
        
        return out


class FrequencyAwareInteractionBlock(nn.Module):
    """FIB: Frequency-aware Interaction Block.
    
    Pipeline:
        1. DWT decomposition → LL (low-freq) + {LH, HL, HH} (high-freq)
        2. Cross-attention: low-freq queries attend to high-freq keys/values
        3. Cross-attention: high-freq queries attend to low-freq keys/values
        4. IDWT reconstruction → enhanced features
    
    Args:
        embed_dim (int): Feature channel dimension. Default: 256.
        num_heads (int): Number of attention heads. Default: 8.
        dwt_level (int): DWT decomposition level. Default: 1.
        dropout (float): Dropout rate. Default: 0.1.
    """
    
    def __init__(self, embed_dim=256, num_heads=8, dwt_level=1, dropout=0.1):
        super().__init__()
        self.dwt_level = dwt_level
        self.embed_dim = embed_dim
        
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        
        # Normalization layers
        self.norm_low = nn.LayerNorm(embed_dim)
        self.norm_high = nn.LayerNorm(embed_dim)
        
        # Cross-attention: low-freq attends to high-freq
        self.low_to_high_attn = FrequencyCrossAttention(embed_dim, num_heads, dropout)
        
        # Cross-attention: high-freq attends to low-freq
        self.high_to_low_attn = FrequencyCrossAttention(embed_dim, num_heads, dropout)
        
        # High-freq fusion (merge LH, HL, HH)
        self.high_freq_proj = nn.Sequential(
            nn.Conv2d(embed_dim * 3, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        
        # High-freq split (back to LH, HL, HH)
        self.high_freq_split = nn.Conv2d(embed_dim, embed_dim * 3, 1, bias=False)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            out: (B, C, H, W) frequency-enhanced feature map
        """
        B, C, H, W = x.shape
        residual = x
        
        # Step 1: DWT decomposition
        ll, lh, hl, hh = self.dwt(x)  # each (B, C, H/2, W/2)
        h2, w2 = ll.shape[2], ll.shape[3]
        
        # Merge high-freq subbands
        high_freq = torch.cat([lh, hl, hh], dim=1)  # (B, 3C, H/2, W/2)
        high_freq = self.high_freq_proj(high_freq)   # (B, C, H/2, W/2)
        
        # Flatten for attention
        low_flat = ll.flatten(2).transpose(1, 2)      # (B, H/2*W/2, C)
        high_flat = high_freq.flatten(2).transpose(1, 2)  # (B, H/2*W/2, C)
        
        # Normalize
        low_normed = self.norm_low(low_flat)
        high_normed = self.norm_high(high_flat)
        
        # Step 2: Bidirectional cross-attention
        low_enhanced = low_flat + self.low_to_high_attn(low_normed, high_normed)
        high_enhanced = high_flat + self.high_to_low_attn(high_normed, low_normed)
        
        # FFN
        low_enhanced = low_enhanced + self.ffn(self.norm_ffn(low_enhanced))
        
        # Step 3: Reshape back to spatial
        ll_out = low_enhanced.transpose(1, 2).reshape(B, C, h2, w2)
        high_out = high_enhanced.transpose(1, 2).reshape(B, C, h2, w2)
        
        # Split high-freq back to LH, HL, HH
        high_split = self.high_freq_split(high_out)  # (B, 3C, H/2, W/2)
        lh_out, hl_out, hh_out = high_split.chunk(3, dim=1)
        
        # Step 4: IDWT reconstruction
        out = self.idwt(ll_out, lh_out, hl_out, hh_out)
        
        # Residual connection
        out = residual + out
        
        return out
