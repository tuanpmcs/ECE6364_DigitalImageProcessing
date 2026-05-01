from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int,
        stride: int,
        padding: int,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, height, width


class MixFFN(nn.Module):
    def __init__(self, embed_dim: int, expansion: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = embed_dim * expansion
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.fc1(x)
        batch, tokens, channels = x.shape
        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class EfficientSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, sr_ratio: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(embed_dim, embed_dim)
        self.kv = nn.Linear(embed_dim, embed_dim * 2)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(embed_dim, embed_dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(embed_dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q = self.q(x).reshape(batch, tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.sr is not None:
            reduced = x.transpose(1, 2).reshape(batch, channels, height, width)
            reduced = self.sr(reduced).reshape(batch, channels, -1).transpose(1, 2)
            reduced = self.norm(reduced)
        else:
            reduced = x
        kv = self.kv(reduced).reshape(batch, -1, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        attention = self.attn_drop(attention)
        context = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        context = self.proj(context)
        return self.proj_drop(context)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        drop_path_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = EfficientSelfAttention(embed_dim, num_heads=num_heads, sr_ratio=sr_ratio, dropout=dropout)
        self.drop_path = DropPath(drop_path_prob)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = MixFFN(embed_dim, expansion=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        x = x + self.drop_path(self.ffn(self.norm2(x), height, width))
        return x


class MixTransformerStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        sr_ratio: int,
        patch_size: int,
        stride: int,
        padding: int,
        drop_path_probs: list[float],
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(in_channels, embed_dim, patch_size, stride, padding)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    sr_ratio=sr_ratio,
                    dropout=dropout,
                    drop_path_prob=drop_path_probs[idx],
                )
                for idx in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x, height, width = self.patch_embed(x)
        for block in self.blocks:
            x = block(x, height, width)
        x = self.norm(x)
        feature = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], height, width)
        return feature, height, width


class SegFormerHead(nn.Module):
    def __init__(self, in_channels: list[int], decoder_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(channels, decoder_dim) for channels in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * len(in_channels), decoder_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        projected: list[torch.Tensor] = []
        for feature, projection in zip(features, self.projections):
            batch, channels, height, width = feature.shape
            tokens = feature.flatten(2).transpose(1, 2)
            tokens = projection(tokens)
            projected_feature = tokens.transpose(1, 2).reshape(batch, -1, height, width)
            if projected_feature.shape[-2:] != target_size:
                projected_feature = F.interpolate(
                    projected_feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            projected.append(projected_feature)
        fused = self.fuse(torch.cat(projected, dim=1))
        return self.classifier(fused)


class SegFormerB0(nn.Module):
    def __init__(self, num_classes: int = 5, decoder_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        embed_dims = [32, 64, 160, 256]
        depths = [2, 2, 2, 2]
        num_heads = [1, 2, 5, 8]
        sr_ratios = [8, 4, 2, 1]
        patch_sizes = [7, 3, 3, 3]
        strides = [4, 2, 2, 2]
        paddings = [3, 1, 1, 1]
        drop_path_rates = torch.linspace(0, 0.1, sum(depths)).tolist()

        stages: list[nn.Module] = []
        in_channels = 3
        offset = 0
        for idx, embed_dim in enumerate(embed_dims):
            depth = depths[idx]
            stage = MixTransformerStage(
                in_channels=in_channels,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads[idx],
                sr_ratio=sr_ratios[idx],
                patch_size=patch_sizes[idx],
                stride=strides[idx],
                padding=paddings[idx],
                drop_path_probs=drop_path_rates[offset : offset + depth],
                dropout=dropout,
            )
            stages.append(stage)
            in_channels = embed_dim
            offset += depth
        self.stages = nn.ModuleList(stages)
        self.decode_head = SegFormerHead(embed_dims, decoder_dim, num_classes, dropout)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= max(module.groups, 1)
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        features: list[torch.Tensor] = []
        current = x
        for stage in self.stages:
            current, _, _ = stage(current)
            features.append(current)
        logits = self.decode_head(features)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
