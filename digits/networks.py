"""Compact, weight-tied classifiers for 8 × 8 grayscale digits."""

import torch
from torch import nn

_WIDTH = 32
_CHANNELS = (24, 48)
_MIDDLE = 4
_STAGE_DEPTH = 3


class _Repeat(nn.Sequential):
    """Register the blocks once, then reapply the whole group in order."""

    def __init__(self, passes: int, *blocks: nn.Module):
        super().__init__(*blocks)
        self.passes = passes

    def forward(self, x):
        for _ in range(self.passes):
            x = super().forward(x)
        return x


def _mlp(width):
    return nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class _PatchTokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(1, _WIDTH, 2, stride=2)
        self.position = nn.Parameter(torch.empty(1, 16, _WIDTH))
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x):
        return self.project(x).flatten(2).transpose(1, 2) + self.position


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(_WIDTH)
        self.attention = nn.MultiheadAttention(_WIDTH, 4, batch_first=True)
        self.mixer = nn.Sequential(nn.LayerNorm(_WIDTH), _mlp(_WIDTH))

    def forward(self, x):
        tokens = self.norm(x)
        x = x + self.attention(tokens, tokens, tokens, need_weights=False)[0]
        return x + self.mixer(x)


class _TokenMean(nn.Module):
    def forward(self, x):
        return x.mean(dim=1)


class _ChannelNorm(nn.LayerNorm):
    """Normalize channels independently at each spatial site of an NCHW tensor."""

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.mixer = nn.Sequential(nn.LayerNorm(channels), _mlp(channels))
        self.scale = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, x):
        features = self.depthwise(x).movedim(1, -1)
        return x + (self.scale * self.mixer(features)).movedim(-1, 1)


class _Classifier(nn.Sequential):
    def forward(self, x):
        if x.shape[1:] != (1, 8, 8):
            raise ValueError("Expected images with shape [batch, 1, 8, 8]")
        return super().forward(x)


def _validate(family, passes):
    if family not in ("vit", "convnext"):
        raise ValueError("family must be 'vit' or 'convnext'")
    if type(passes) is not int or passes not in (1, 2):
        raise ValueError("passes must be 1 or 2")


def build_network(family: str, passes: int) -> nn.Module:
    """Build a fresh classifier returning ten logits. The caller sets the seed."""
    _validate(family, passes)
    if family == "vit":
        return _Classifier(
            _PatchTokens(),
            TransformerBlock(),
            _Repeat(passes, *(TransformerBlock() for _ in range(_MIDDLE))),
            TransformerBlock(),
            nn.LayerNorm(_WIDTH),
            _TokenMean(),
            nn.Linear(_WIDTH, 10),
        )

    def stage(channels):
        return _Repeat(passes, *(ConvNeXtBlock(channels) for _ in range(_STAGE_DEPTH)))

    low, high = _CHANNELS
    return _Classifier(
        nn.Conv2d(1, low, 3, padding=1),
        _ChannelNorm(low),
        stage(low),
        _ChannelNorm(low),
        nn.Conv2d(low, high, 2, stride=2),
        stage(high),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.LayerNorm(high),
        nn.Linear(high, 10),
    )


def network_cost(family: str, passes: int) -> dict[str, int]:
    """Count trainable scalars and per-image forward MACs as in docs/NETWORKS.md."""
    # A shape-only model counts real parameter definitions without consuming RNG.
    with torch.device("meta"):
        model = build_network(family, passes)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if family == "vit":
        d, n = _WIDTH, 16
        calls = 2 + _MIDDLE * passes
        # Q, K, V, output and both MLP projections, then QK^T and attention × V.
        block = 12 * n * d**2 + 2 * n**2 * d
        macs = n * 4 * d + calls * block + 10 * d
    else:
        low, high = _CHANNELS
        calls = 2 * _STAGE_DEPTH * passes
        stages = sum(
            sites * (9 * c + 8 * c**2) for sites, c in zip((64, 16), _CHANNELS, strict=True)
        )
        macs = 64 * 9 * low + 16 * 4 * low * high + _STAGE_DEPTH * passes * stages + 10 * high
    return {"parameters": parameters, "macs": macs, "block_calls": calls}
