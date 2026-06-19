"""A configurable Vision Transformer with attention extraction for rollout.

Everything the experiments vary is a constructor argument:
  patch_size, embed_dim, depth, num_heads, mlp_ratio, dropout, pool, use_pe.
The attention probabilities of every block can be returned (return_attn=True)
so we can compute attention rollout for the visualizations.
"""
import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]               # each (B, heads, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj_drop(self.proj(out))
        return out, (attn if return_attn else None)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x, return_attn=False):
        y, attn = self.attn(self.norm1(x), return_attn=return_attn)
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x, attn


class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=256, depth=6, num_heads=8, mlp_ratio=2.0,
                 dropout=0.0, pool="cls", use_pe=True, distill_token=False):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        assert pool in ("cls", "mean")
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.pool = pool
        self.use_pe = use_pe
        self.grid = img_size // patch_size
        self.num_patches = self.grid ** 2
        mlp_hidden = int(embed_dim * mlp_ratio)

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.distill_token = distill_token
        if pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            num_tokens = self.num_patches + 1
        else:
            self.cls_token = None
            num_tokens = self.num_patches
        if distill_token:
            assert pool == "cls", "distill token requires CLS pooling"
            self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # DeiT distillation token
            num_tokens += 1
        else:
            self.dist_token = None
        self.num_tokens = num_tokens

        if use_pe:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        else:
            self.pos_embed = None
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_hidden, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.dist_head = nn.Linear(embed_dim, num_classes) if distill_token else None

        self._init_weights()

    def _init_weights(self):
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, return_attn=False, return_pair=False):
        B = x.shape[0]
        x = self.patch_embed(x)               # (B, D, grid, grid)
        x = x.flatten(2).transpose(1, 2)      # (B, num_patches, D)
        prefix = []
        if self.cls_token is not None:
            prefix.append(self.cls_token.expand(B, -1, -1))
        if self.dist_token is not None:
            prefix.append(self.dist_token.expand(B, -1, -1))  # [CLS, distill, patches]
        if prefix:
            x = torch.cat(prefix + [x], dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        attns = []
        for blk in self.blocks:
            x, attn = blk(x, return_attn=return_attn)
            if return_attn:
                attns.append(attn)
        x = self.norm(x)

        if self.dist_token is not None:
            cls_logits = self.head(x[:, 0])
            dist_logits = self.dist_head(x[:, 1])
            if return_pair:                     # training: keep both heads separate
                return cls_logits, dist_logits
            # DeiT inference: average the two heads (sum of softmaxes; argmax-equivalent)
            out = cls_logits.softmax(-1) + dist_logits.softmax(-1)
            return (out, attns) if return_attn else out

        feat = x[:, 0] if self.pool == "cls" else x.mean(dim=1)
        logits = self.head(feat)
        if return_attn:
            return logits, attns
        return logits


def build_vit(cfg: dict) -> ViT:
    return ViT(**cfg)
