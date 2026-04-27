"""
AirMOTR: Unified Real-Time Pedestrian Detection and Multi-Object Tracking
Framework for Complex Airport Scenes.

This module assembles the complete AirMOTR architecture:
    - ResNet-50 + SS2D backbone
    - FPN neck
    - FIB + QCE + ASCG enhancement cascade
    - Deformable DETR-style decoder (detection heads)
    - MM-Tracker (Motion Mamba + MMLoss)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .backbone import build_resnet50_ss2d
from .enhancement import (
    FrequencyAwareInteractionBlock,
    QueryDrivenContextExtractor,
    AdaptiveSpatialChannelGate,
)
from .tracker import MotionMamba, MMTracker
from .loss import MotionMarginLoss


class FPN(nn.Module):
    """Feature Pyramid Network for multi-scale feature extraction."""
    
    def __init__(self, in_channels_list, out_channels, num_outs=4):
        super().__init__()
        self.num_outs = num_outs
        
        # Lateral connections
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list
        ])
        
        # Output convolutions
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in range(num_outs)
        ])
    
    def forward(self, features):
        """
        Args:
            features: list of (B, C_i, H_i, W_i) multi-scale features from backbone
        Returns:
            fpn_outs: list of (B, out_channels, H_i, W_i) FPN features
        """
        # Lateral connections
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]
        
        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="bilinear", align_corners=False
            )
        
        # Output convolutions
        fpn_outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]
        
        return fpn_outs


class AirMOTR(nn.Module):
    """AirMOTR: Complete detection and tracking model.
    
    Args:
        config (dict): Model configuration dictionary.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        model_cfg = config["model"]
        
        # === Backbone: ResNet-50 + SS2D ===
        self.backbone = build_resnet50_ss2d(
            ss2d_config=model_cfg["backbone"]["ss2d"],
            pretrained=model_cfg["backbone"].get("pretrained", True),
            frozen_stages=model_cfg["backbone"].get("frozen_stages", 1),
        )
        
        # === Neck: FPN ===
        neck_cfg = model_cfg["neck"]
        self.fpn = FPN(
            in_channels_list=neck_cfg["in_channels"],
            out_channels=neck_cfg["out_channels"],
            num_outs=neck_cfg.get("num_outs", 4),
        )
        
        # === Enhancement Modules ===
        enh_cfg = model_cfg["enhancement"]
        out_channels = neck_cfg["out_channels"]
        
        # FIB: Frequency-aware Interaction Block
        self.fib = FrequencyAwareInteractionBlock(
            embed_dim=enh_cfg["fib"]["embed_dim"],
            num_heads=enh_cfg["fib"]["num_heads"],
            dwt_level=enh_cfg["fib"]["dwt_level"],
        ) if enh_cfg["fib"]["enabled"] else nn.Identity()
        
        # QCE: Query-driven Context Extractor
        self.qce = QueryDrivenContextExtractor(
            embed_dim=enh_cfg["qce"]["embed_dim"],
            num_heads=enh_cfg["qce"]["num_heads"],
            num_queries=enh_cfg["qce"]["num_queries"],
        ) if enh_cfg["qce"]["enabled"] else nn.Identity()
        
        # ASCG: Adaptive Spatial-Channel Gate
        self.ascg = AdaptiveSpatialChannelGate(
            in_channels=enh_cfg["ascg"]["in_channels"],
            reduction_ratio=enh_cfg["ascg"]["reduction_ratio"],
        ) if enh_cfg["ascg"]["enabled"] else nn.Identity()
        
        # === Detection Head ===
        dec_cfg = model_cfg["decoder"]
        self.num_queries = dec_cfg["num_queries"]
        self.hidden_dim = dec_cfg["hidden_dim"]
        
        # Detection queries
        self.query_embed = nn.Embedding(self.num_queries, self.hidden_dim * 2)
        
        # Simplified detection head (full version uses Deformable DETR decoder)
        self.class_head = nn.Linear(self.hidden_dim, model_cfg["head"]["num_classes"])
        self.bbox_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 4),  # (cx, cy, w, h) normalized
        )
        
        # === MM-Tracker ===
        tracker_cfg = model_cfg["tracker"]["motion_mamba"]
        self.mm_tracker = MMTracker(
            feature_dim=out_channels,
            motion_dim=tracker_cfg["motion_dim"],
            correlation_radius=tracker_cfg["correlation_radius"],
            num_scales=tracker_cfg["num_scales"],
        ) if tracker_cfg["enabled"] else None
        
        # === Loss ===
        loss_cfg = config.get("loss", {})
        mm_cfg = loss_cfg.get("mmloss", {})
        self.mmloss = MotionMarginLoss(
            alpha_0=mm_cfg.get("alpha_0", 0.5),
            beta_init=mm_cfg.get("beta_init", 0.1),
            delta=mm_cfg.get("delta", 0.5),
        )
        
        self.loss_weights = {
            "bbox": loss_cfg.get("bbox_weight", 5.0),
            "giou": loss_cfg.get("giou_weight", 2.0),
            "mm": loss_cfg.get("mm_weight", 1.0),
            "id": loss_cfg.get("id_weight", 1.0),
        }
        
        # Previous frame features (for tracking)
        self._prev_features = None
    
    def forward(self, images, targets=None, prev_images=None):
        """
        Args:
            images: (B, 3, H, W) input images
            targets: optional list of dicts with 'boxes', 'labels', 'track_ids'
            prev_images: (B, 3, H, W) previous frame images (for tracking)
        
        Returns:
            If training:
                loss_dict: dict of loss components
            If inference:
                results: dict with 'pred_boxes', 'pred_scores', 'pred_classes',
                         'motion_map' (if tracking)
        """
        # === Feature Extraction ===
        backbone_features = self.backbone(images)
        fpn_features = self.fpn(backbone_features)
        
        # === Enhancement Cascade ===
        # Apply FIB → QCE → ASCG on the highest-resolution FPN level
        # (In practice, applied to all or selected levels)
        enhanced_features = []
        for i, feat in enumerate(fpn_features):
            feat = self.fib(feat)
            feat = self.qce(feat)
            feat = self.ascg(feat)
            enhanced_features.append(feat)
        
        # === Detection ===
        # Use the multi-scale features for detection
        # Simplified: use the first (highest-res) level
        det_feat = enhanced_features[0]  # (B, C, H/4, W/4)
        B, C, H_f, W_f = det_feat.shape
        
        # Flatten and apply queries
        feat_flat = rearrange(det_feat, "b c h w -> b (h w) c")
        
        # Query embeddings
        query_embed = self.query_embed.weight  # (N, 2*D)
        query_pos, query_content = query_embed.split(self.hidden_dim, dim=-1)
        query_content = query_content.unsqueeze(0).expand(B, -1, -1)
        
        # Simplified attention (full version uses multi-scale deformable attention)
        attn_weights = torch.einsum("bnd,bmd->bnm", query_content, feat_flat) / (C ** 0.5)
        attn_weights = attn_weights.softmax(dim=-1)
        query_out = torch.einsum("bnm,bmc->bnc", attn_weights, feat_flat)
        
        # Prediction heads
        pred_logits = self.class_head(query_out)  # (B, N, num_classes)
        pred_boxes = self.bbox_head(query_out).sigmoid()  # (B, N, 4)
        
        # === Motion Tracking ===
        motion_map = None
        motion_features = None
        
        if self.mm_tracker is not None and prev_images is not None:
            prev_backbone = self.backbone(prev_images)
            prev_fpn = self.fpn(prev_backbone)
            prev_feat = prev_fpn[0]
            
            # Apply same enhancement to previous frame
            prev_feat = self.fib(prev_feat)
            prev_feat = self.qce(prev_feat)
            prev_feat = self.ascg(prev_feat)
            
            motion_map, motion_features = self.mm_tracker(
                enhanced_features[0], prev_feat
            )
        
        # === Loss Computation (Training) ===
        if self.training and targets is not None:
            loss_dict = self._compute_losses(
                pred_logits, pred_boxes, targets,
                motion_map, motion_features, query_out
            )
            return loss_dict
        
        # === Inference ===
        results = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_scores": pred_logits.sigmoid().max(dim=-1)[0],
            "pred_classes": pred_logits.sigmoid().argmax(dim=-1),
        }
        
        if motion_map is not None:
            results["motion_map"] = motion_map
            results["motion_features"] = motion_features
        
        return results
    
    def _compute_losses(self, pred_logits, pred_boxes, targets,
                        motion_map, motion_features, query_out):
        """Compute all loss components (simplified version)."""
        loss_dict = {}
        
        # Classification loss (focal loss)
        # Note: Full implementation uses Hungarian matching
        loss_dict["loss_cls"] = F.binary_cross_entropy_with_logits(
            pred_logits, torch.zeros_like(pred_logits)  # Placeholder
        )
        
        # Box regression loss
        loss_dict["loss_bbox"] = torch.tensor(0.0, device=pred_logits.device)
        loss_dict["loss_giou"] = torch.tensor(0.0, device=pred_logits.device)
        
        # Motion margin loss
        if motion_map is not None:
            gt_motion = torch.zeros_like(motion_map)  # Placeholder
            track_ids = torch.zeros(
                pred_logits.shape[0], pred_logits.shape[1],
                dtype=torch.long, device=pred_logits.device
            )
            
            mm_loss, mm_dict = self.mmloss(
                motion_map, gt_motion, query_out, track_ids
            )
            loss_dict["loss_mm"] = mm_loss * self.loss_weights["mm"]
        
        return loss_dict
    
    @torch.no_grad()
    def inference(self, images, prev_images=None, score_threshold=0.5):
        """Run inference on a batch of images.
        
        Args:
            images: (B, 3, H, W) input images
            prev_images: (B, 3, H, W) previous frame (optional, for tracking)
            score_threshold: detection confidence threshold
        
        Returns:
            list of dicts, each containing 'boxes', 'scores', 'labels'
        """
        self.eval()
        results = self.forward(images, prev_images=prev_images)
        
        batch_results = []
        for b in range(images.shape[0]):
            scores = results["pred_scores"][b]
            keep = scores > score_threshold
            
            batch_results.append({
                "boxes": results["pred_boxes"][b][keep],
                "scores": scores[keep],
                "labels": results["pred_classes"][b][keep],
            })
        
        return batch_results
