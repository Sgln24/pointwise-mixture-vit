"""Compact CIFAR ViT built on timm's VisionTransformer with a swappable normalization layer."""
import functools

import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from .norms import CURVES, NORM_MODULES, MixtureNorm, PointwiseNorm, PowerErfNorm

# kind -> description (names used on the command line)
NORM_KINDS = {
    "ln": "LayerNorm baseline",
    "dyt": "exact DyT: tanh, no shift (s = 0, frozen)",
    "derf": "Derf: erf with learnable shift",
    "softsign": "shifted softsign",
    "mix": "3-curve per-layer convex mixture (the method)",
    "mix_fixed": "control (a): fixed equal weights 1/3 each",
    "powerf": "control (b): odd single-curve family sign(u)erf((|u|+eps)^p)",
    "mix2": "control (c): 2-curve per-layer mixture erf + softsign (1 logit)",
    "mix2_fixed": "control (c0): frozen 2-curve equal weights 0.5 erf + 0.5 softsign",
    "mix_shared": "control (e): mixture with phi shared across layers",
}


def make_norm_layer(kind: str, alpha0: float = 0.5):
    """Return a callable dim -> nn.Module, as timm expects for norm_layer.

    Only functions / functools.partial with keyword args are accepted by timm's get_norm_layer.
    Create a fresh factory per model (mix_shared creates one shared parameter).
    """
    if kind == "ln":
        return functools.partial(nn.LayerNorm, eps=1e-6)
    if kind == "dyt":
        return functools.partial(PointwiseNorm, curve_name="tanh", alpha0=alpha0, learn_shift=False)
    if kind == "derf":
        return functools.partial(PointwiseNorm, curve_name="erf", alpha0=alpha0, learn_shift=True)
    if kind == "softsign":
        return functools.partial(PointwiseNorm, curve_name="softsign", alpha0=alpha0, learn_shift=True)
    if kind == "mix":
        return functools.partial(MixtureNorm, curves=CURVES, alpha0=alpha0)
    if kind == "mix_fixed":
        return functools.partial(MixtureNorm, curves=CURVES, alpha0=alpha0, learn_weights=False)
    if kind == "powerf":
        return functools.partial(PowerErfNorm, alpha0=alpha0)
    if kind == "mix2":
        return functools.partial(MixtureNorm, curves=("erf", "softsign"), alpha0=alpha0, anchor_last=True)
    if kind == "mix2_fixed":
        return functools.partial(MixtureNorm, curves=("erf", "softsign"), alpha0=alpha0, learn_weights=False, anchor_last=True)
    if kind == "mix_shared":
        import torch
        shared = nn.Parameter(torch.zeros(len(CURVES)))

        def layer(dim, **kw):  # kw: device/dtype from timm
            return MixtureNorm(dim, curves=CURVES, alpha0=alpha0, shared_phi=shared, **kw)

        return layer
    raise ValueError(f"unknown norm kind {kind}; choose from {list(NORM_KINDS)}")


def build_vit(norm_kind="derf", depth=6, embed_dim=192, num_heads=3, mlp_ratio=4.0,
              num_classes=100, img_size=32, patch_size=4, alpha0=0.5, drop_path=0.1):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, num_classes=num_classes,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
        qkv_bias=True, class_token=True, global_pool="token",
        drop_path_rate=drop_path, norm_layer=make_norm_layer(norm_kind, alpha0),
    )


def norm_report(model: nn.Module):
    """Per-layer learned scalars (alpha, s, mixture weights, p) in network order."""
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, NORM_MODULES):
            row = {"layer": name, "type": type(m).__name__,
                   "alpha": float(m.alpha.detach()), "s": float(m.s.detach())}
            if isinstance(m, MixtureNorm):
                row["curves"] = list(m.curves)
                row["w"] = [float(v) for v in m.weights().detach().cpu()]
            if isinstance(m, PowerErfNorm):
                row["p"] = float(m.p().detach())
            if isinstance(m, PointwiseNorm):
                row["curve"] = m.curve_name
            rows.append(row)
    return rows
