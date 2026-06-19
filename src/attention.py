"""Attention rollout (Abnar & Zuidema, 2020) for the ViT models.

Given the per-layer attention maps, we average over heads, add the identity to
account for the residual connection, row-normalize, and multiply across layers.
The CLS->patch row (or the token-averaged row for mean-pooling models) is then
reshaped to the patch grid and upsampled to image resolution for overlay.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def attention_rollout(model, image, device, head_fusion="mean"):
    """image: (3,H,W) normalized tensor. Returns a (H,W) heatmap in [0,1]."""
    model.eval()
    x = image.unsqueeze(0).to(device)
    _, attns = model(x, return_attn=True)   # list of (1, heads, N, N)

    n = attns[0].size(-1)
    result = torch.eye(n, device=device)
    for attn in attns:
        a = attn[0]                                   # (heads, N, N)
        a = a.mean(0) if head_fusion == "mean" else a.max(0)[0]
        a = a + torch.eye(n, device=device)           # residual
        a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result

    if model.pool == "cls":
        mask = result[0, 1:]                          # CLS attention to patches
    else:
        mask = result.mean(0)                         # mean over tokens
    grid = int(round(mask.numel() ** 0.5))
    mask = mask.reshape(1, 1, grid, grid)
    mask = F.interpolate(mask, size=image.shape[-2:], mode="bilinear", align_corners=False)
    mask = mask[0, 0].cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask
