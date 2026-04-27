"""
SS2D (Selective Scan 2D) Block
Two-dimensional Selective State Space Model for efficient long-range
spatial dependency modeling in the backbone feature extractor.

Reference: VMamba (Liu et al., 2024), Mamba (Gu & Dao, 2023)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class SelectiveScanCore(nn.Module):
    """Core selective scan operation for 1D sequences.
    
    Implements the discretized SSM:
        x_t = A_bar * x_{t-1} + B_bar * u_t
        y_t = C * x_t + D * u_t
    where A_bar, B_bar are input-dependent (selective).
    """
    
    def __init__(self, d_model, d_state=16, dt_rank="auto", expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        
        # Input projection: projects input to inner dimension
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # Depthwise conv for local context
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner,
            bias=True,
        )
        
        # SSM parameters projection
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        
        # dt (discretization step) projection
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # A parameter (initialized as structured matrix)
        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32),
                   "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        
        # D parameter (skip connection)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        
    def forward(self, x):
        """
        Args:
            x: (B, L, D) input sequence
        Returns:
            y: (B, L, D) output sequence
        """
        B, L, D = x.shape
        
        # Input projection and split into two branches
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)
        
        # Depthwise conv for local context
        x_branch = rearrange(x_branch, "b l d -> b d l")
        x_branch = self.conv1d(x_branch)
        x_branch = rearrange(x_branch, "b d l -> b l d")
        x_branch = F.silu(x_branch)
        
        # Project to get dt, B, C
        x_dbl = self.x_proj(x_branch)  # (B, L, dt_rank + 2*d_state)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        
        # Discretize dt
        dt = self.dt_proj(dt)  # (B, L, d_inner)
        dt = F.softplus(dt)
        
        # Get A from log parameterization
        A = -torch.exp(self.A_log)  # (d_inner, d_state)
        
        # Selective scan (sequential for correctness; optimized version uses CUDA kernels)
        y = self._selective_scan(x_branch, dt, A, B_param, C_param, self.D)
        
        # Gate with z branch
        y = y * F.silu(z)
        
        # Output projection
        y = self.out_proj(y)
        
        return y
    
    def _selective_scan(self, u, dt, A, B, C, D):
        """Selective scan implementation.
        
        Args:
            u: (B, L, d_inner) input
            dt: (B, L, d_inner) discretization steps
            A: (d_inner, d_state) state matrix
            B: (B, L, d_state) input matrix
            C: (B, L, d_state) output matrix
            D: (d_inner,) skip connection
        Returns:
            y: (B, L, d_inner) output
        """
        batch_size, seq_len, d_inner = u.shape
        d_state = A.shape[1]
        
        # Discretize: A_bar = exp(dt * A), B_bar = dt * B
        dt_A = torch.einsum("bld,dn->bldn", dt, A)  # (B, L, d_inner, d_state)
        A_bar = torch.exp(dt_A)
        dt_B = torch.einsum("bld,bln->bldn", dt, B)  # (B, L, d_inner, d_state)
        
        # Sequential scan
        x = torch.zeros(batch_size, d_inner, d_state, device=u.device, dtype=u.dtype)
        ys = []
        
        for i in range(seq_len):
            x = A_bar[:, i] * x + dt_B[:, i] * u[:, i, :, None]
            y_i = torch.einsum("bdn,bn->bd", x, C[:, i])
            ys.append(y_i)
        
        y = torch.stack(ys, dim=1)  # (B, L, d_inner)
        y = y + u * D[None, None, :]
        
        return y


class SS2DBlock(nn.Module):
    """SS2D Block: Multi-directional selective scan for 2D feature maps.
    
    Scans the 2D feature map along multiple directions (default: 4 directions -
    left-to-right, right-to-left, top-to-bottom, bottom-to-top) and merges
    the results to capture global spatial dependencies.
    
    Args:
        d_model (int): Input/output channel dimension.
        d_state (int): SSM state dimension. Default: 16.
        num_directions (int): Number of scan directions (2, 4, or 8). Default: 4.
        expand (float): Channel expansion ratio. Default: 2.0.
        dt_rank (str or int): Rank of dt projection. Default: "auto".
        drop_path (float): Drop path rate. Default: 0.0.
    """
    
    def __init__(self, d_model, d_state=16, num_directions=4, expand=2.0,
                 dt_rank="auto", drop_path=0.0):
        super().__init__()
        self.d_model = d_model
        self.num_directions = num_directions
        
        self.norm = nn.LayerNorm(d_model)
        
        # One selective scan core per direction
        self.scans = nn.ModuleList([
            SelectiveScanCore(d_model, d_state, dt_rank, expand)
            for _ in range(num_directions)
        ])
        
        # Merge projections from multiple directions
        self.merge_proj = nn.Linear(d_model * num_directions, d_model, bias=False)
        
        # Drop path for regularization
        self.drop_path = nn.Identity() if drop_path == 0.0 else DropPath(drop_path)
        
    def _flatten_2d_to_sequences(self, x):
        """Convert 2D feature map to multiple 1D scan sequences.
        
        Args:
            x: (B, C, H, W) feature map
        Returns:
            sequences: list of (B, L, C) tensors, one per scan direction
        """
        B, C, H, W = x.shape
        sequences = []
        
        # Direction 0: left-to-right (row-major)
        seq_lr = rearrange(x, "b c h w -> b (h w) c")
        sequences.append(seq_lr)
        
        # Direction 1: right-to-left (reversed row-major)
        seq_rl = torch.flip(seq_lr, dims=[1])
        sequences.append(seq_rl)
        
        if self.num_directions >= 4:
            # Direction 2: top-to-bottom (column-major)
            seq_tb = rearrange(x, "b c h w -> b (w h) c")
            sequences.append(seq_tb)
            
            # Direction 3: bottom-to-top (reversed column-major)
            seq_bt = torch.flip(seq_tb, dims=[1])
            sequences.append(seq_bt)
        
        if self.num_directions >= 8:
            # Direction 4-7: diagonal scans
            seq_diag1 = self._diagonal_scan(x, reverse=False, anti=False)
            seq_diag2 = self._diagonal_scan(x, reverse=True, anti=False)
            seq_diag3 = self._diagonal_scan(x, reverse=False, anti=True)
            seq_diag4 = self._diagonal_scan(x, reverse=True, anti=True)
            sequences.extend([seq_diag1, seq_diag2, seq_diag3, seq_diag4])
        
        return sequences
    
    def _diagonal_scan(self, x, reverse=False, anti=False):
        """Diagonal scan of 2D feature map."""
        B, C, H, W = x.shape
        if anti:
            x = torch.flip(x, dims=[3])  # Flip horizontally for anti-diagonal
        
        # Collect elements along diagonals
        diag_elements = []
        for d in range(H + W - 1):
            for i in range(max(0, d - W + 1), min(d + 1, H)):
                j = d - i
                diag_elements.append(x[:, :, i, j])
        
        seq = torch.stack(diag_elements, dim=1)  # (B, L, C)
        if reverse:
            seq = torch.flip(seq, dims=[1])
        return seq
    
    def _reconstruct_from_sequence(self, seq, H, W, direction_idx):
        """Reconstruct 2D feature map from 1D scan sequence."""
        B, L, C = seq.shape
        
        if direction_idx == 0:  # left-to-right
            return rearrange(seq, "b (h w) c -> b c h w", h=H, w=W)
        elif direction_idx == 1:  # right-to-left
            seq = torch.flip(seq, dims=[1])
            return rearrange(seq, "b (h w) c -> b c h w", h=H, w=W)
        elif direction_idx == 2:  # top-to-bottom
            return rearrange(seq, "b (w h) c -> b c h w", h=H, w=W)
        elif direction_idx == 3:  # bottom-to-top
            seq = torch.flip(seq, dims=[1])
            return rearrange(seq, "b (w h) c -> b c h w", h=H, w=W)
        else:
            # For diagonal scans, use simple reshape (approximate)
            return rearrange(seq[:, :H*W, :], "b (h w) c -> b c h w", h=H, w=W)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            out: (B, C, H, W) output feature map with long-range dependencies
        """
        B, C, H, W = x.shape
        residual = x
        
        # Normalize
        x_flat = rearrange(x, "b c h w -> b (h w) c")
        x_flat = self.norm(x_flat)
        x_normed = rearrange(x_flat, "b (h w) c -> b c h w", h=H, w=W)
        
        # Multi-directional scan
        sequences = self._flatten_2d_to_sequences(x_normed)
        
        # Apply selective scan in each direction
        scan_outputs = []
        for i, (scan_module, seq) in enumerate(zip(self.scans, sequences)):
            out_seq = scan_module(seq)  # (B, L, C)
            scan_outputs.append(out_seq)
        
        # Reconstruct and merge
        reconstructed = []
        for i, out_seq in enumerate(scan_outputs):
            if i < 4:
                feat_2d = self._reconstruct_from_sequence(out_seq, H, W, i)
            else:
                feat_2d = self._reconstruct_from_sequence(out_seq, H, W, i)
            reconstructed.append(feat_2d)
        
        # Concatenate along channel dimension and merge
        merged = torch.cat(reconstructed, dim=1)  # (B, C*num_dir, H, W)
        merged = rearrange(merged, "b c h w -> b (h w) c")
        merged = self.merge_proj(merged)  # (B, H*W, C)
        merged = rearrange(merged, "b (h w) c -> b c h w", h=H, w=W)
        
        # Residual connection
        out = residual + self.drop_path(merged)
        
        return out


class SS2DBackbone(nn.Module):
    """Wrapper that inserts SS2D blocks after each ResNet stage."""
    
    def __init__(self, resnet, ss2d_config):
        super().__init__()
        self.resnet = resnet
        
        # Get channel dimensions from ResNet stages
        stage_channels = [256, 512, 1024, 2048]
        
        self.ss2d_blocks = nn.ModuleList([
            SS2DBlock(
                d_model=ch,
                d_state=ss2d_config.get("state_dim", 16),
                num_directions=ss2d_config.get("num_directions", 4),
                expand=ss2d_config.get("expand_ratio", 2.0),
                dt_rank=ss2d_config.get("dt_rank", "auto"),
            )
            for ch in stage_channels
        ])
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input image
        Returns:
            features: list of (B, C_i, H_i, W_i) multi-scale features
        """
        features = []
        
        # ResNet stem
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        # Stage 1-4 with SS2D blocks
        for i, (layer, ss2d) in enumerate(zip(
            [self.resnet.layer1, self.resnet.layer2,
             self.resnet.layer3, self.resnet.layer4],
            self.ss2d_blocks
        )):
            x = layer(x)
            x = ss2d(x)  # Apply SS2D after each stage
            features.append(x)
        
        return features


class DropPath(nn.Module):
    """Drop paths (stochastic depth) per sample."""
    
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        output = x / keep_prob * random_tensor
        return output
