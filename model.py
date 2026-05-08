"""
model.py
========
Deep Spatial-Temporal Encoder (DSTE) for activity recognition / fall detection.

Architecture:
  Input  : (Batch, T, J, 3)   – T frames, J joints, 3 coordinates
  ┌──────────────────────────────────────────────────────────┐
  │  Spatial Encoder  (per-frame joint feature extraction)   │
  │    - Linear projection: J×3 → d_spatial                 │
  │    - Joint-wise attention (self-attention over joints)   │
  └───────────────────┬──────────────────────────────────────┘
                      │  (B, T, d_spatial)
  ┌───────────────────▼──────────────────────────────────────┐
  │  Temporal Encoder  (GRU over time)                       │
  │    - Bi-directional GRU                                  │
  │    - Temporal attention pooling                          │
  └───────────────────┬──────────────────────────────────────┘
                      │  (B, d_temporal)
  ┌───────────────────▼──────────────────────────────────────┐
  │  MG-FD  Feature Decorrelation                            │
  │    - Batch-normalised linear layer                       │
  │    - Decorrelation regularisation term (returned)        │
  └───────────────────┬──────────────────────────────────────┘
                      │  (B, d_feat)
  ┌───────────────────▼──────────────────────────────────────┐
  │  Classifier  (Softmax)                                   │
  │    - Linear → 4 classes                                  │
  └──────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# SPATIAL ENCODER  – per-frame joint feature extraction
# ─────────────────────────────────────────────────────────────
class SpatialEncoder(nn.Module):
    """
    Extracts spatial features from all joints in a single frame.

    Input : (B, T, J, 3)
    Output: (B, T, d_spatial)
    """

    def __init__(self, num_joints: int, in_channels: int = 3,
                 d_spatial: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_joints = num_joints
        self.d_spatial  = d_spatial

        # Project each joint's 3-D coordinates into d_spatial / num_joints
        d_proj = d_spatial  # dimension for attention
        self.joint_proj = nn.Linear(in_channels, d_proj)

        # Multi-head self-attention over joints (spatial relationships)
        self.attn = nn.MultiheadAttention(embed_dim = d_proj,
                                           num_heads  = num_heads,
                                           dropout    = dropout,
                                           batch_first = True)
        self.norm1 = nn.LayerNorm(d_proj)

        # Feed-forward after attention
        self.ffn = nn.Sequential(
            nn.Linear(d_proj, d_proj * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_proj * 2, d_spatial),
        )
        self.norm2 = nn.LayerNorm(d_spatial)

        # Pool over joints → single frame vector
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, J, 3)
        returns: (B, T, d_spatial)
        """
        B, T, J, C = x.shape
        # Flatten time into batch for parallel processing
        x_flat = x.view(B * T, J, C)                     # (B*T, J, 3)
        x_proj = self.joint_proj(x_flat)                 # (B*T, J, d)

        # Self-attention over joints
        attn_out, _ = self.attn(x_proj, x_proj, x_proj) # (B*T, J, d)
        x_proj = self.norm1(x_proj + attn_out)

        # FFN
        x_proj = self.norm2(x_proj + self.ffn(x_proj))  # (B*T, J, d)

        # Pool over joints
        # AdaptiveAvgPool1d expects (B, C, L)
        x_pool = x_proj.permute(0, 2, 1)                # (B*T, d, J)
        x_pool = self.pool(x_pool).squeeze(-1)           # (B*T, d)

        x_out = x_pool.view(B, T, self.d_spatial)        # (B, T, d)
        return x_out


# ─────────────────────────────────────────────────────────────
# TEMPORAL ENCODER  – GRU over frame sequence
# ─────────────────────────────────────────────────────────────
class TemporalEncoder(nn.Module):
    """
    Models temporal dynamics using a bidirectional GRU with attention pooling.

    Input : (B, T, d_spatial)
    Output: (B, d_temporal)
    """

    def __init__(self, d_spatial: int = 128, d_temporal: int = 256,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.d_temporal = d_temporal

        self.gru = nn.GRU(
            input_size  = d_spatial,
            hidden_size = d_temporal // 2,   # bidirectional → full d_temporal
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # Temporal attention: learn which frames matter most
        self.attn_score = nn.Linear(d_temporal, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, d_spatial)
        returns: (B, d_temporal)
        """
        gru_out, _ = self.gru(x)         # (B, T, d_temporal)

        # Attention pooling over time
        scores = self.attn_score(gru_out).squeeze(-1)   # (B, T)
        weights = F.softmax(scores, dim=1).unsqueeze(-1) # (B, T, 1)
        context = (gru_out * weights).sum(dim=1)         # (B, d_temporal)

        return context


# ─────────────────────────────────────────────────────────────
# MG-FD  – Multi-Grain Feature Decorrelation
# ─────────────────────────────────────────────────────────────
class MGFDLayer(nn.Module):
    """
    Feature decorrelation layer.

    Applies Batch Normalization (which implicitly decorrelates features)
    plus a linear projection. An additional decorrelation regularization
    loss is computed on the feature covariance matrix (penalizes correlated
    features, similar to Barlow Twins / VICReg approach).

    Input : (B, d_in)
    Output: (B, d_out), decorr_loss scalar
    """

    def __init__(self, d_in: int = 256, d_out: int = 128, dropout: float = 0.3):
        super().__init__()
        self.bn   = nn.BatchNorm1d(d_in)
        self.proj = nn.Linear(d_in, d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        """
        Returns (features, decorr_loss)
        """
        x = self.bn(x)
        x = F.gelu(x)
        feat = self.drop(self.proj(x))   # (B, d_out)

        # Decorrelation loss: penalize off-diagonal of feature covariance
        if self.training:
            # Normalise features along batch
            feat_norm = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
            B, D = feat_norm.shape
            cov = (feat_norm.T @ feat_norm) / (B - 1)       # (D, D)
            # Zero out diagonal, penalize magnitude of off-diagonal
            off_diag = cov - torch.diag(torch.diag(cov))
            decorr_loss = (off_diag ** 2).sum() / D
        else:
            decorr_loss = torch.tensor(0.0, device=x.device)

        return feat, decorr_loss


# ─────────────────────────────────────────────────────────────
# MPCT  – Multi-Path Consistency Training helper
# ─────────────────────────────────────────────────────────────
def mpct_consistency_loss(logits_a: torch.Tensor,
                           logits_b: torch.Tensor,
                           temperature: float = 1.0) -> torch.Tensor:
    """
    Consistency loss between predictions on two augmented views of the same
    sample (used during training to enforce temporal stability).

    Computes KL divergence between softmax distributions.

    Args:
        logits_a, logits_b: (B, num_classes) raw logits for two views
        temperature        : softens the distribution

    Returns:
        scalar consistency loss
    """
    p_a = F.log_softmax(logits_a / temperature, dim=-1)
    p_b = F.softmax(logits_b / temperature, dim=-1)
    loss = F.kl_div(p_a, p_b, reduction='batchmean')
    return loss


# ─────────────────────────────────────────────────────────────
# FULL DSTE MODEL
# ─────────────────────────────────────────────────────────────
class DSTEModel(nn.Module):
    """
    Complete Deep Spatial-Temporal Encoder for activity / fall recognition.

    Usage:
        model = DSTEModel(num_joints=33, num_classes=4)
        logits, decorr_loss = model(skeleton_tensor)   # training
        logits, _           = model(skeleton_tensor)   # inference (decorr=0)
    """

    def __init__(self,
                 num_joints    : int   = 33,
                 in_channels   : int   = 3,
                 d_spatial     : int   = 128,
                 d_temporal    : int   = 256,
                 d_feat        : int   = 128,
                 num_heads     : int   = 4,
                 num_gru_layers: int   = 2,
                 num_classes   : int   = 4,
                 dropout       : float = 0.3):
        super().__init__()

        self.spatial_enc  = SpatialEncoder(
            num_joints  = num_joints,
            in_channels = in_channels,
            d_spatial   = d_spatial,
            num_heads   = num_heads,
            dropout     = dropout,
        )
        self.temporal_enc = TemporalEncoder(
            d_spatial   = d_spatial,
            d_temporal  = d_temporal,
            num_layers  = num_gru_layers,
            dropout     = dropout,
        )
        self.mgfd = MGFDLayer(
            d_in  = d_temporal,
            d_out = d_feat,
            dropout = dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_feat, d_feat // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_feat // 2, num_classes),
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, T, J, C)  skeleton tensor

        Returns:
            logits      : (B, num_classes)
            decorr_loss : scalar (0 during eval)
        """
        spatial_feat  = self.spatial_enc(x)         # (B, T, d_spatial)
        temporal_feat = self.temporal_enc(spatial_feat)  # (B, d_temporal)
        feat, decorr_loss = self.mgfd(temporal_feat)      # (B, d_feat)
        logits = self.classifier(feat)               # (B, num_classes)
        return logits, decorr_loss

    def predict(self, x: torch.Tensor):
        """
        Convenience method for inference.
        Returns (predicted_class_index, confidence_scores).
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            probs      = F.softmax(logits, dim=-1)
            pred       = probs.argmax(dim=-1)
        return pred, probs


# ─────────────────────────────────────────────────────────────
# MODEL FACTORY & CHECKPOINT UTILITIES
# ─────────────────────────────────────────────────────────────
def build_model(num_joints: int = 33, num_classes: int = 4,
                device: str = "cpu") -> DSTEModel:
    """Instantiate and move model to device."""
    model = DSTEModel(num_joints=num_joints, num_classes=num_classes)
    return model.to(device)


def save_checkpoint(model: DSTEModel, optimizer, epoch: int,
                    loss: float, path: str):
    """Save model + optimizer state."""
    torch.save({
        "epoch"       : epoch,
        "model_state" : model.state_dict(),
        "optim_state" : optimizer.state_dict(),
        "loss"        : loss,
    }, path)
    print(f"[Checkpoint] Saved → {path}")


def load_checkpoint(model: DSTEModel, path: str,
                    optimizer=None, device: str = "cpu"):
    """Load model weights (and optionally optimizer state)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    epoch = ckpt.get("epoch", 0)
    loss  = ckpt.get("loss", float("inf"))
    print(f"[Checkpoint] Loaded epoch {epoch}, loss={loss:.4f} from {path}")
    return epoch, loss
