"""Point-wise normalization replacements (statistics-free) for Vision Transformers.

All modules compute   y = gamma * f(alpha * x + s) + beta   with scalar alpha, s per layer and
per-channel gamma, beta (same role as in LayerNorm). They differ only in f:

  PointwiseNorm  : one fixed curve (tanh -> DyT, erf -> Derf, softsign)
  MixtureNorm    : convex mixture  f(u) = sum_k w_k * curve_k(u),  w = softmax(phi)
  PowerErfNorm   : odd single-curve family  sign(u) * (erf((|u|+eps)^p) - erf(eps^p)), p = exp(kappa)

References: Zhu et al. 2025 (DyT), Chen et al. 2026 (Derf; official code: zlab-princeton/Derf).
The formulas here are written from the papers; compare with the official Derf layer before
reporting results and credit that repository in the paper.
"""
import torch
import torch.nn as nn

CURVES = ("tanh", "erf", "softsign")


def curve(name: str, u: torch.Tensor) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(u)
    if name == "erf":
        return torch.erf(u)
    if name == "softsign":  # u / (1 + |u|), 1-D scalar form of Holonorm
        return u / (1.0 + u.abs())
    raise ValueError(f"unknown curve {name}")


class _PointwiseBase(nn.Module):
    def __init__(self, dim: int, alpha0: float = 0.5, learn_shift: bool = True,
                 device=None, dtype=None):  # device/dtype: timm passes these factory kwargs
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0), **kw))
        # s = 0 and frozen reproduces the original DyT (no shift)
        self.s = nn.Parameter(torch.zeros((), **kw), requires_grad=learn_shift)
        self.gamma = nn.Parameter(torch.ones(dim, **kw))
        self.beta = nn.Parameter(torch.zeros(dim, **kw))

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * x.float() + self.s  # computed in fp32 for stability

    def post(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (self.gamma * y + self.beta).to(x.dtype)


class PointwiseNorm(_PointwiseBase):
    """Single fixed curve: 'tanh' (DyT if learn_shift=False), 'erf' (Derf), 'softsign'."""

    def __init__(self, dim, curve_name="erf", alpha0=0.5, learn_shift=True, device=None, dtype=None):
        super().__init__(dim, alpha0, learn_shift, device, dtype)
        self.curve_name = curve_name

    def forward(self, x):
        return self.post(curve(self.curve_name, self.pre(x)), x)


class MixtureNorm(_PointwiseBase):
    """Convex mixture of curves with weights w = softmax(phi).

    learn_weights=False  -> control (a): fixed equal weights (phi stays 0).
    anchor_last=True     -> phi has K-1 entries and the last logit is fixed at 0, so for K=2
                            w = (sigmoid(eta), 1 - sigmoid(eta))  (control (c), 1 shape DOF).
    shared_phi           -> pass one nn.Parameter to share the logits across layers (control (e)).
    """

    def __init__(self, dim, curves=CURVES, alpha0=0.5, learn_shift=True,
                 learn_weights=True, anchor_last=False, shared_phi=None, device=None, dtype=None):
        super().__init__(dim, alpha0, learn_shift, device, dtype)
        self.curves = tuple(curves)
        self.anchor_last = anchor_last
        k = len(self.curves)
        if shared_phi is not None:
            self.phi = shared_phi
        else:
            n = k - 1 if anchor_last else k
            self.phi = nn.Parameter(torch.zeros(n, device=device, dtype=dtype), requires_grad=learn_weights)

    def weights(self) -> torch.Tensor:
        phi = self.phi
        if self.anchor_last:
            phi = torch.cat([phi, phi.new_zeros(1)])
        return torch.softmax(phi.float(), dim=0)

    def forward(self, x):
        u = self.pre(x)
        w = self.weights()
        y = sum(w[i] * curve(c, u) for i, c in enumerate(self.curves))
        return self.post(y, x)


class PowerErfNorm(_PointwiseBase):
    """Control (b): odd, symmetric 1-parameter shape family, non-redundant with alpha.

    psi_p(u) = sign(u) * (erf((|u| + eps)^p) - erf(eps^p)),  p = exp(kappa) clamped to [p_min, p_max].
    p > 1 lowers the slope near zero. Watch gradient norms near u = 0 for p < 1 (steep slope);
    fallbacks: eps = 1e-3 or p in [1, 2].
    """

    def __init__(self, dim, alpha0=0.5, learn_shift=True, eps=1e-6, p_min=0.5, p_max=2.0,
                 device=None, dtype=None):
        super().__init__(dim, alpha0, learn_shift, device, dtype)
        self.kappa = nn.Parameter(torch.zeros((), device=device, dtype=dtype))
        self.eps, self.p_min, self.p_max = eps, p_min, p_max

    def p(self) -> torch.Tensor:
        return torch.exp(self.kappa).clamp(self.p_min, self.p_max)

    def forward(self, x):
        u = self.pre(x)
        p = self.p()
        a = u.abs() + self.eps
        y = torch.sign(u) * (torch.erf(a ** p) - torch.erf(self.eps ** p))
        return self.post(y, x)


NORM_MODULES = (PointwiseNorm, MixtureNorm, PowerErfNorm)
