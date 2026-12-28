"""Visual encoders: small CNN, ViT-Tiny / ViT-S, and optional frozen DINOv2-small."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_wm.config import ModelConfig


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: list[int], embed_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_channels
        for ch in channels:
            layers.extend(
                [
                    nn.Conv2d(prev, ch, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(num_groups=min(8, ch), num_channels=ch),
                    nn.GELU(),
                ]
            )
            prev = ch
        self.backbone = nn.Sequential(*layers)
        self.proj = nn.Linear(prev, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(images)
        pooled = feat.mean(dim=(-2, -1))
        return self.proj(pooled)


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.proj(images)
        return x.flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    def __init__(
        self,
        image_size: int,
        in_channels: int,
        embed_dim: int,
        depth: int,
        heads: int,
        patch_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} must be divisible by patch_size {patch_size}")
        n_patches = (image_size // patch_size) ** 2
        self.patch = PatchEmbed(in_channels, embed_dim, patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(images)
        cls = self.cls.expand(images.shape[0], -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class DinoV2Encoder(nn.Module):
    """Frozen DINOv2-small. Weights load from torch.hub on first construction."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        try:
            backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
        except Exception as exc:  # pragma: no cover - network / hub failures
            raise RuntimeError(
                "Could not load DINOv2-small from torch.hub. Check network access, or set model.encoder to cnn/vit_small."
            ) from exc
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        self.proj = nn.Linear(384, embed_dim)

    def train(self, mode: bool = True) -> "DinoV2Encoder":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # DINOv2 expects ImageNet-normalized inputs at a multiple of 14.
        mean = images.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = images.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        x = (images - mean) / std
        size = int(math.ceil(x.shape[-1] / 14) * 14)
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = self.backbone(x)
        return self.proj(feat)


def build_visual_encoder(cfg: ModelConfig, image_size: int, in_channels: int = 3) -> nn.Module:
    name = cfg.encoder
    if name == "cnn":
        encoder: nn.Module = ConvEncoder(in_channels, cfg.cnn_channels, cfg.embed_dim)
    elif name in {"vit_tiny", "vit_small"}:
        if name == "vit_tiny":
            dim = cfg.embed_dim
            depth = cfg.vit_depth or 6
            heads = cfg.vit_heads or 4
            patch = cfg.vit_patch_size or 8
        else:
            dim = 384
            depth = cfg.vit_depth or 12
            heads = cfg.vit_heads or 6
            patch = 16
            if image_size % patch != 0:
                patch = cfg.vit_patch_size or 8
        if image_size % patch != 0:
            raise ValueError(f"image_size {image_size} must be divisible by ViT patch size {patch}")
        encoder = TinyViT(image_size, in_channels, dim, depth, heads, patch, cfg.dropout)
        if dim != cfg.embed_dim:
            encoder = nn.Sequential(encoder, nn.Linear(dim, cfg.embed_dim))
    elif name == "dinov2_small":
        encoder = DinoV2Encoder(cfg.embed_dim)
    else:
        raise ValueError(f"Unknown encoder {name!r}")
    if cfg.freeze_encoder and name != "dinov2_small":
        for param in encoder.parameters():
            param.requires_grad = False
    return encoder


class ObservationEncoder(nn.Module):
    """Encode multi-camera images plus proprioceptive state into one latent."""

    def __init__(
        self,
        visual: nn.Module,
        embed_dim: int,
        state_dim: int,
        n_cameras: int,
    ) -> None:
        super().__init__()
        self.visual = visual
        self.n_cameras = n_cameras
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
        )
        self.fuse_norm = nn.LayerNorm(embed_dim)

    def fuse_prenorm(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        vis = self.encode_visual(images)
        proprio = self.state_mlp(state)
        return self.fuse(torch.cat([vis, proprio], dim=-1))

    def encode_visual(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B, Cam, C, H, W] or [B, C, H, W] -> [B, D_vis]."""
        if images.ndim == 4:
            images = images.unsqueeze(1)
        b, cam, c, h, w = images.shape
        flat = images.reshape(b * cam, c, h, w)
        return self.visual(flat).reshape(b, cam, -1).mean(dim=1)

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """images: [B, Cam, C, H, W] or [B, C, H, W]; state: [B, S]."""
        # LayerNorm keeps the latent scale stable. VICReg is also applied to the
        # pre-norm features so the norm cannot hide a collapsed code and then
        # amplify frame-to-frame noise.
        return self.fuse_norm(self.fuse_prenorm(images, state))
