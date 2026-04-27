"""
MMLoss (Motion Margin Loss)

Adaptively adjusts association boundaries based on per-target motion
magnitude, improving tracking robustness for both slow-moving and
fast-moving airport passengers.

The margin for each target is computed as:
    margin_i = clamp(alpha_0 + beta * ||v_i||, 0, delta)

where:
    - alpha_0: base margin (default: 0.5)
    - beta: learnable motion scaling factor (initialized: 0.1)
    - ||v_i||: motion magnitude of target i
    - delta: upper clamp bound (default: 0.5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MotionMarginLoss(nn.Module):
    """Motion Margin Loss for adaptive track association.
    
    For each target, computes a motion-dependent margin that loosens
    the association boundary for fast-moving targets and tightens it
    for slow-moving targets.
    
    The loss encourages:
        - Positive pairs (same identity): distance < threshold - margin
        - Negative pairs (different identity): distance > threshold + margin
    
    Args:
        alpha_0 (float): Base margin. Default: 0.5.
        beta_init (float): Initial motion scaling factor (learnable). Default: 0.1.
        delta (float): Upper bound for margin clamping. Default: 0.5.
    """
    
    def __init__(self, alpha_0=0.5, beta_init=0.1, delta=0.5):
        super().__init__()
        self.alpha_0 = alpha_0
        self.delta = delta
        
        # Learnable motion scaling factor
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))
    
    def compute_margin(self, motion_magnitude):
        """Compute per-target adaptive margin.
        
        Args:
            motion_magnitude: (N,) L2 norm of motion vector for each target
        Returns:
            margin: (N,) adaptive margin for each target
        """
        # Eq: margin_i = clamp(alpha_0 + beta * ||v_i||, 0, delta)
        margin = self.alpha_0 + self.beta.abs() * motion_magnitude
        margin = torch.clamp(margin, min=0.0, max=self.delta)
        return margin
    
    def forward(self, pred_motion, gt_motion, track_embeddings, track_ids):
        """
        Compute Motion Margin Loss.
        
        Args:
            pred_motion: (B, 2, H, W) predicted motion map (dx, dy)
            gt_motion: (B, 2, H, W) ground-truth motion map
            track_embeddings: (B, N, D) track feature embeddings
            track_ids: (B, N) integer track identity labels (-1 for no track)
        
        Returns:
            loss: scalar, combined motion regression + margin association loss
            loss_dict: dict with individual loss components
        """
        batch_size = pred_motion.shape[0]
        total_motion_loss = 0.0
        total_margin_loss = 0.0
        num_valid = 0
        
        for b in range(batch_size):
            # === Motion regression loss ===
            motion_loss = F.smooth_l1_loss(pred_motion[b], gt_motion[b])
            total_motion_loss += motion_loss
            
            # === Margin-based association loss ===
            embeddings = track_embeddings[b]  # (N, D)
            ids = track_ids[b]                # (N,)
            
            # Filter valid tracks
            valid_mask = ids >= 0
            if valid_mask.sum() < 2:
                continue
            
            valid_embeddings = embeddings[valid_mask]  # (M, D)
            valid_ids = ids[valid_mask]                # (M,)
            M = valid_embeddings.shape[0]
            
            # Compute pairwise distances
            dist_matrix = torch.cdist(
                valid_embeddings.unsqueeze(0),
                valid_embeddings.unsqueeze(0),
                p=2
            ).squeeze(0)  # (M, M)
            
            # Compute motion magnitude per target
            # Sample motion at target center locations (simplified: use mean)
            motion_mag = torch.norm(gt_motion[b], dim=0)  # (H, W)
            avg_motion = motion_mag.mean()  # Simplified: use global average
            
            # Per-target motion magnitude (in production, sample at target bbox centers)
            target_motion = avg_motion.expand(M)
            margins = self.compute_margin(target_motion)  # (M,)
            
            # Pairwise margin: average of margins for each pair
            margin_matrix = (margins.unsqueeze(0) + margins.unsqueeze(1)) / 2  # (M, M)
            
            # Identity matrix: same ID = positive pair
            id_match = (valid_ids.unsqueeze(0) == valid_ids.unsqueeze(1)).float()
            id_diff = 1.0 - id_match
            
            # Remove diagonal
            diag_mask = ~torch.eye(M, dtype=torch.bool, device=embeddings.device)
            
            # Positive loss: same-ID pairs should be close (within threshold - margin)
            pos_loss = (dist_matrix - (1.0 - margin_matrix)).clamp(min=0) * id_match * diag_mask
            
            # Negative loss: different-ID pairs should be far (beyond threshold + margin)
            neg_loss = ((1.0 + margin_matrix) - dist_matrix).clamp(min=0) * id_diff * diag_mask
            
            num_pairs = diag_mask.sum().float().clamp(min=1)
            margin_loss = (pos_loss.sum() + neg_loss.sum()) / num_pairs
            
            total_margin_loss += margin_loss
            num_valid += 1
        
        # Average over batch
        total_motion_loss = total_motion_loss / batch_size
        total_margin_loss = total_margin_loss / max(num_valid, 1)
        
        loss = total_motion_loss + total_margin_loss
        
        loss_dict = {
            "loss_motion_reg": total_motion_loss.detach(),
            "loss_margin_assoc": total_margin_loss.detach() if isinstance(total_margin_loss, torch.Tensor) else total_margin_loss,
            "beta": self.beta.detach().abs().item(),
        }
        
        return loss, loss_dict
