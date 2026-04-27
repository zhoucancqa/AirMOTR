"""
Motion Mamba (MM) Module and MM-Tracker

Combines local correlation and global bidirectional Mamba scanning
to generate accurate inter-frame motion maps for multi-object tracking.

The MM module replaces traditional optical flow with an efficient
learned motion representation using:
    1. Multi-scale local correlation volumes (radius r=4)
    2. BiMamba: bidirectional selective scan for global motion patterns
    3. Motion map generation for track association
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class LocalCorrelation(nn.Module):
    """Compute local correlation volumes between consecutive frame features.
    
    For each spatial position, computes correlation with a local
    neighborhood of radius r in the reference frame.
    
    Args:
        radius (int): Search radius for local correlation. Default: 4.
        num_scales (int): Number of pyramid scales. Default: 3.
    """
    
    def __init__(self, radius=4, num_scales=3):
        super().__init__()
        self.radius = radius
        self.num_scales = num_scales
        self.output_dim = num_scales * (2 * radius + 1) ** 2
    
    def _compute_correlation(self, feat1, feat2):
        """Compute dense correlation between two feature maps.
        
        Args:
            feat1: (B, C, H, W) features from frame t
            feat2: (B, C, H, W) features from frame t-1
        Returns:
            corr: (B, (2r+1)^2, H, W) local correlation volume
        """
        B, C, H, W = feat1.shape
        r = self.radius
        
        # Normalize features
        feat1 = F.normalize(feat1, dim=1)
        feat2 = F.normalize(feat2, dim=1)
        
        # Pad feat2 for local correlation
        feat2_padded = F.pad(feat2, [r, r, r, r], mode="constant", value=0)
        
        # Extract local patches and compute correlation
        corr_list = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                feat2_shifted = feat2_padded[:, :, r+dy:r+dy+H, r+dx:r+dx+W]
                corr = (feat1 * feat2_shifted).sum(dim=1, keepdim=True)
                corr_list.append(corr)
        
        corr = torch.cat(corr_list, dim=1)  # (B, (2r+1)^2, H, W)
        return corr
    
    def forward(self, feat_curr, feat_prev):
        """
        Args:
            feat_curr: (B, C, H, W) current frame features
            feat_prev: (B, C, H, W) previous frame features
        Returns:
            corr_volume: (B, num_scales*(2r+1)^2, H, W) multi-scale correlation
        """
        corr_volumes = []
        
        f_curr = feat_curr
        f_prev = feat_prev
        
        for s in range(self.num_scales):
            corr = self._compute_correlation(f_curr, f_prev)
            corr_volumes.append(corr)
            
            # Downsample for next scale
            if s < self.num_scales - 1:
                f_curr = F.avg_pool2d(f_curr, 2)
                f_prev = F.avg_pool2d(f_prev, 2)
                # Upsample correlation back to original resolution
                corr_volumes[-1] = F.interpolate(
                    corr_volumes[-1], size=(feat_curr.shape[2], feat_curr.shape[3]),
                    mode="bilinear", align_corners=False
                )
        
        return torch.cat(corr_volumes, dim=1)


class BiMambaBlock(nn.Module):
    """Bidirectional Mamba block for motion feature extraction.
    
    Processes the correlation volume with forward and backward
    selective scans to capture both local and long-range motion patterns.
    
    Args:
        d_model (int): Input/output dimension. Default: 64.
        d_state (int): SSM state dimension. Default: 16.
        expand (float): Channel expansion ratio. Default: 2.0.
    """
    
    def __init__(self, d_model=64, d_state=16, expand=2.0):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state
        
        # Forward scan parameters
        self.in_proj_fwd = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d_fwd = nn.Conv1d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner)
        self.x_proj_fwd = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_fwd = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        A_fwd = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_log_fwd = nn.Parameter(torch.log(A_fwd))
        self.D_fwd = nn.Parameter(torch.ones(self.d_inner))
        
        # Backward scan parameters
        self.in_proj_bwd = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d_bwd = nn.Conv1d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner)
        self.x_proj_bwd = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_bwd = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        A_bwd = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_log_bwd = nn.Parameter(torch.log(A_bwd))
        self.D_bwd = nn.Parameter(torch.ones(self.d_inner))
        
        # Merge forward and backward
        self.merge = nn.Linear(self.d_inner * 2, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
    
    def _scan_direction(self, x, in_proj, conv1d, x_proj, dt_proj, A_log, D_param):
        """Run selective scan in one direction."""
        B, L, _ = x.shape
        
        xz = in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)
        
        x_branch = rearrange(x_branch, "b l d -> b d l")
        x_branch = conv1d(x_branch)
        x_branch = rearrange(x_branch, "b d l -> b l d")
        x_branch = F.silu(x_branch)
        
        x_dbl = x_proj(x_branch)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(A_log)
        
        # Simplified scan (production would use CUDA kernel)
        y = self._ssm_scan(x_branch, dt, A, B_param, C_param, D_param)
        y = y * F.silu(z)
        
        return y
    
    def _ssm_scan(self, u, dt, A, B, C, D):
        """Selective scan with chunked computation for efficiency."""
        B_size, L, d_inner = u.shape
        d_state = A.shape[1]
        
        # Use chunked scan for memory efficiency
        chunk_size = min(L, 256)
        num_chunks = (L + chunk_size - 1) // chunk_size
        
        x = torch.zeros(B_size, d_inner, d_state, device=u.device, dtype=u.dtype)
        outputs = []
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, L)
            
            dt_chunk = dt[:, start:end]
            B_chunk = B[:, start:end]
            C_chunk = C[:, start:end]
            u_chunk = u[:, start:end]
            
            for i in range(end - start):
                dt_A = torch.einsum("bd,dn->bdn", dt_chunk[:, i], A)
                A_bar = torch.exp(dt_A)
                dt_B_i = torch.einsum("bd,bn->bdn", dt_chunk[:, i], B_chunk[:, i])
                
                x = A_bar * x + dt_B_i * u_chunk[:, i, :, None]
                y_i = torch.einsum("bdn,bn->bd", x, C_chunk[:, i])
                outputs.append(y_i)
        
        y = torch.stack(outputs, dim=1)
        y = y + u * D[None, None, :]
        return y
    
    def forward(self, x):
        """
        Args:
            x: (B, L, C) input sequence
        Returns:
            out: (B, L, C) bidirectionally scanned output
        """
        residual = x
        x_normed = self.norm(x)
        
        # Forward scan
        y_fwd = self._scan_direction(
            x_normed, self.in_proj_fwd, self.conv1d_fwd,
            self.x_proj_fwd, self.dt_proj_fwd, self.A_log_fwd, self.D_fwd
        )
        
        # Backward scan (reverse sequence)
        x_rev = torch.flip(x_normed, dims=[1])
        y_bwd = self._scan_direction(
            x_rev, self.in_proj_bwd, self.conv1d_bwd,
            self.x_proj_bwd, self.dt_proj_bwd, self.A_log_bwd, self.D_bwd
        )
        y_bwd = torch.flip(y_bwd, dims=[1])  # Reverse back
        
        # Merge bidirectional outputs
        y_merged = torch.cat([y_fwd, y_bwd], dim=-1)
        out = self.merge(y_merged)
        
        return residual + out


class MotionMamba(nn.Module):
    """Motion Mamba module for inter-frame motion map generation.
    
    Combines local correlation volumes with BiMamba processing to
    produce dense motion maps for track association.
    
    Args:
        in_channels (int): Input feature channels. Default: 256.
        motion_dim (int): Motion feature dimension (Cm). Default: 64.
        correlation_radius (int): Local correlation search radius. Default: 4.
        num_scales (int): Number of correlation pyramid scales. Default: 3.
        d_state (int): Mamba state dimension. Default: 16.
        num_bimamba_layers (int): Number of BiMamba layers. Default: 2.
    """
    
    def __init__(self, in_channels=256, motion_dim=64, correlation_radius=4,
                 num_scales=3, d_state=16, num_bimamba_layers=2):
        super().__init__()
        self.motion_dim = motion_dim
        
        # Local correlation
        self.local_corr = LocalCorrelation(radius=correlation_radius, num_scales=num_scales)
        corr_channels = num_scales * (2 * correlation_radius + 1) ** 2
        
        # Project correlation volume to motion dimension
        self.corr_proj = nn.Sequential(
            nn.Conv2d(corr_channels, motion_dim * 2, 1, bias=False),
            nn.BatchNorm2d(motion_dim * 2),
            nn.GELU(),
            nn.Conv2d(motion_dim * 2, motion_dim, 1, bias=False),
            nn.BatchNorm2d(motion_dim),
        )
        
        # BiMamba layers for global motion pattern extraction
        self.bimamba_layers = nn.ModuleList([
            BiMambaBlock(d_model=motion_dim, d_state=d_state)
            for _ in range(num_bimamba_layers)
        ])
        
        # Motion map head: output 2D displacement field
        self.motion_head = nn.Sequential(
            nn.Conv2d(motion_dim, motion_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(motion_dim),
            nn.GELU(),
            nn.Conv2d(motion_dim, 2, 1),  # 2 channels: dx, dy displacement
        )
    
    def forward(self, feat_curr, feat_prev):
        """
        Args:
            feat_curr: (B, C, H, W) current frame features
            feat_prev: (B, C, H, W) previous frame features
        Returns:
            motion_map: (B, 2, H, W) predicted displacement field (dx, dy)
            motion_features: (B, Cm, H, W) intermediate motion features
        """
        B, C, H, W = feat_curr.shape
        
        # Step 1: Multi-scale local correlation
        corr_volume = self.local_corr(feat_curr, feat_prev)  # (B, corr_ch, H, W)
        
        # Step 2: Project to motion dimension
        motion_feat = self.corr_proj(corr_volume)  # (B, Cm, H, W)
        
        # Step 3: BiMamba processing for global motion patterns
        motion_seq = rearrange(motion_feat, "b c h w -> b (h w) c")
        
        for bimamba in self.bimamba_layers:
            motion_seq = bimamba(motion_seq)
        
        motion_feat = rearrange(motion_seq, "b (h w) c -> b c h w", h=H, w=W)
        
        # Step 4: Generate motion map
        motion_map = self.motion_head(motion_feat)  # (B, 2, H, W)
        
        return motion_map, motion_feat


class MMTracker(nn.Module):
    """MM-Tracker: Motion Mamba-based multi-object tracker.
    
    Integrates the MotionMamba module with track management logic
    including motion-aware association using predicted displacement fields.
    
    Args:
        feature_dim (int): Input feature dimension. Default: 256.
        motion_dim (int): Motion feature dimension. Default: 64.
        correlation_radius (int): Local correlation radius. Default: 4.
        num_scales (int): Correlation pyramid scales. Default: 3.
        track_threshold (float): Detection score threshold. Default: 0.4.
    """
    
    def __init__(self, feature_dim=256, motion_dim=64, correlation_radius=4,
                 num_scales=3, track_threshold=0.4):
        super().__init__()
        
        self.motion_mamba = MotionMamba(
            in_channels=feature_dim,
            motion_dim=motion_dim,
            correlation_radius=correlation_radius,
            num_scales=num_scales,
        )
        
        self.track_threshold = track_threshold
        
        # Track embedding projection
        self.track_embed = nn.Sequential(
            nn.Linear(feature_dim + motion_dim + 4, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
    
    def forward(self, feat_curr, feat_prev, detections=None):
        """
        Args:
            feat_curr: (B, C, H, W) current frame features
            feat_prev: (B, C, H, W) previous frame features
            detections: optional dict with 'boxes' (B, N, 4) and 'scores' (B, N)
        Returns:
            motion_map: (B, 2, H, W) displacement field
            motion_features: (B, Cm, H, W) motion feature map
        """
        motion_map, motion_features = self.motion_mamba(feat_curr, feat_prev)
        
        return motion_map, motion_features
