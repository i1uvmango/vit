"""Hybrid CNN+ViT: replace the single-stride patchify conv with a small
convolutional stem, injecting CNN locality bias into the tokenizer while
keeping the transformer encoder identical to the ViT baseline.

The stem downsamples 32x32 -> 8x8 (factor 4), producing 64 tokens of embed_dim
-- EXACTLY the same token count as the patch_size=4 ViT baseline. So the only
thing that differs from the baseline is HOW patches become tokens (a strided
conv stem with 3x3 receptive fields and BN/ReLU vs one 4x4 stride-4 conv).
This isolates the twist effect for the Figure 10 comparison.

Reference idea: Xiao et al., "Early Convolutions Help Transformers See Better".
"""
import torch
import torch.nn as nn

from .vit import Block


class ConvStem(nn.Module):
    """Lightweight 32x32x3 -> 8x8xembed_dim convolutional tokenizer.

    PARAM-CONTROLLED BY DESIGN: two narrow 3x3 stride-2 convs (overlapping local
    receptive fields = the locality bias the patchify conv lacks) followed by a
    1x1 linear projection to embed_dim (mirroring the baseline's linear patch
    embedding). Total ~36K params vs the baseline patchify conv's ~12K, so the
    hybrid stays within <1% of the 3.20M baseline. The comparison therefore
    isolates *tokenization/locality*, not parameter count.
    """
    def __init__(self, in_chans=3, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, 32, 3, stride=2, padding=1, bias=False),  # 32 -> 16
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),        # 16 -> 8
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, embed_dim, 1, stride=1, padding=0, bias=True),   # 8, linear proj
        )

    def forward(self, x):
        return self.net(x)  # (B, embed_dim, 8, 8)


class HybridViT(nn.Module):
    def __init__(self, img_size=32, in_chans=3, num_classes=10, embed_dim=256,
                 depth=6, num_heads=8, mlp_ratio=2.0, dropout=0.0,
                 pool="cls", use_pe=True):
        super().__init__()
        assert pool in ("cls", "mean")
        self.embed_dim = embed_dim
        self.pool = pool
        self.use_pe = use_pe
        self.grid = 8
        self.num_patches = self.grid ** 2          # 64, matches patch_size=4 baseline
        mlp_hidden = int(embed_dim * mlp_ratio)

        self.stem = ConvStem(in_chans, embed_dim)

        if pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            num_tokens = self.num_patches + 1
        else:
            self.cls_token = None
            num_tokens = self.num_patches
        self.num_tokens = num_tokens

        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim)) if use_pe else None
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_hidden, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x, return_attn=False):
        B = x.shape[0]
        x = self.stem(x)                       # (B, D, 8, 8)
        x = x.flatten(2).transpose(1, 2)       # (B, 64, D)
        if self.cls_token is not None:
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        attns = []
        for blk in self.blocks:
            x, attn = blk(x, return_attn=return_attn)
            if return_attn:
                attns.append(attn)

        x = self.norm(x)
        feat = x[:, 0] if self.pool == "cls" else x.mean(dim=1)
        logits = self.head(feat)
        if return_attn:
            return logits, attns
        return logits


def build_hybrid(cfg: dict) -> HybridViT:
    keys = ("img_size", "in_chans", "num_classes", "embed_dim", "depth",
            "num_heads", "mlp_ratio", "dropout", "pool", "use_pe")
    return HybridViT(**{k: cfg[k] for k in keys if k in cfg})
