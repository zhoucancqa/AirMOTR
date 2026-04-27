"""
QCE (Query-driven Context Extractor)

Aggregates contextual semantics through detection-query guidance.
Detection queries attend to multi-scale features to extract context
that is relevant to the detection task, then this context is used
to modulate the original features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class QueryDrivenContextExtractor(nn.Module):
    """QCE: Query-driven Context Extractor.
    
    Uses learnable detection queries to attend to spatial features,
    aggregating task-relevant contextual information. The extracted
    context is then broadcast back to modulate the feature map.
    
    Pipeline:
        1. Detection queries attend to spatial features (cross-attention)
        2. Context aggregation via attention-weighted feature pooling
        3. Context broadcast and feature modulation
    
    Args:
        embed_dim (int): Feature/query dimension. Default: 256.
        num_heads (int): Number of attention heads. Default: 8.
        num_queries (int): Number of detection queries. Default: 300.
        dropout (float): Dropout rate. Default: 0.1.
    """
    
    def __init__(self, embed_dim=256, num_heads=8, num_queries=300, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.num_queries = num_queries
        
        # Learnable context queries
        self.context_queries = nn.Parameter(
            torch.randn(1, num_queries, embed_dim) * 0.02
        )
        
        # Query-to-feature cross-attention
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        
        # Context aggregation
        self.context_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Feature modulation
        self.modulation = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        
        # Normalization layers
        self.norm_query = nn.LayerNorm(embed_dim)
        self.norm_feat = nn.LayerNorm(embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            out: (B, C, H, W) context-enhanced feature map
        """
        B, C, H, W = x.shape
        residual = x
        
        # Flatten spatial dims
        feat = rearrange(x, "b c h w -> b (h w) c")  # (B, HW, C)
        
        # Expand context queries for batch
        queries = self.context_queries.expand(B, -1, -1)  # (B, N_q, C)
        
        # Normalize
        queries = self.norm_query(queries)
        feat_normed = self.norm_feat(feat)
        
        # Cross-attention: queries attend to spatial features
        q = self.q_proj(queries)  # (B, N_q, C)
        k = self.k_proj(feat_normed)  # (B, HW, C)
        v = self.v_proj(feat_normed)  # (B, HW, C)
        
        # Multi-head attention
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N_q, HW)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Aggregate context
        context = attn @ v  # (B, H, N_q, d)
        context = rearrange(context, "b h n d -> b n (h d)")  # (B, N_q, C)
        context = self.context_proj(context)  # (B, N_q, C)
        
        # Global context: average over queries
        global_context = context.mean(dim=1, keepdim=True)  # (B, 1, C)
        
        # Compute spatial attention map from queries to features
        # This tells each spatial position how relevant it is to detection queries
        spatial_attn = attn.mean(dim=1).mean(dim=1)  # (B, HW) - avg over heads and queries
        spatial_attn = spatial_attn.unsqueeze(-1)  # (B, HW, 1)
        
        # Modulate features
        modulation_gate = self.modulation(global_context)  # (B, 1, C)
        feat_modulated = feat * modulation_gate + feat * spatial_attn
        
        # FFN + residual
        feat_out = feat_modulated + self.ffn(self.norm_out(feat_modulated))
        
        # Reshape back
        out = rearrange(feat_out, "b (h w) c -> b c h w", h=H, w=W)
        out = residual + out
        
        return out
