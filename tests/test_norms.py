"""Run:  python -m tests.test_norms   (CPU, a few seconds)"""
import math

import torch

from src.models import NORM_KINDS, build_vit, norm_report
from src.norms import MixtureNorm, PointwiseNorm, PowerErfNorm, curve

torch.manual_seed(0)
X = torch.randn(4, 7, 16) * 3


def test_curves_odd_and_bounded():
    u = torch.linspace(-5, 5, 101)
    for c in ("tanh", "erf", "softsign"):
        assert torch.allclose(curve(c, u), -curve(c, -u), atol=1e-6), c
        assert curve(c, u).abs().max() <= 1.0 + 1e-6


def test_mixture_special_cases():
    # extreme logits -> single curves
    for i, c in enumerate(("tanh", "erf", "softsign")):
        m = MixtureNorm(16, learn_shift=False)
        with torch.no_grad():
            m.phi[:] = -40.0
            m.phi[i] = 40.0
        ref = PointwiseNorm(16, c, learn_shift=False)
        assert torch.allclose(m(X), ref(X), atol=1e-5), c


def test_mixture_init_uniform_and_fixed():
    m = MixtureNorm(16)
    assert torch.allclose(m.weights(), torch.full((3,), 1 / 3))
    f = MixtureNorm(16, learn_weights=False)
    assert not f.phi.requires_grad


def test_mix2_one_logit():
    m = MixtureNorm(16, curves=("erf", "softsign"), anchor_last=True)
    assert m.phi.numel() == 1
    with torch.no_grad():
        m.phi[0] = 0.7
    s = torch.sigmoid(torch.tensor(0.7))
    assert torch.allclose(m.weights(), torch.stack([s, 1 - s]), atol=1e-6)


def test_powerf_matches_erf_at_p1():
    m = PowerErfNorm(16, learn_shift=False)  # kappa=0 -> p=1
    ref = PointwiseNorm(16, "erf", learn_shift=False)
    assert torch.allclose(m(X), ref(X), atol=1e-4)  # differs only by the eps offset
    y = m(X)
    assert torch.isfinite(y).all()


def test_dyt_frozen_shift():
    m = build_vit("dyt", depth=2)
    assert all((not mod.s.requires_grad) for mod in m.modules() if isinstance(mod, PointwiseNorm))


def test_all_models_forward_backward():
    x = torch.randn(2, 3, 32, 32)
    for kind in NORM_KINDS:
        model = build_vit(kind, depth=2)
        out = model(x)
        assert out.shape == (2, 100), kind
        out.sum().backward()
        n_norms = len(norm_report(model))
        if kind != "ln":
            assert n_norms == 2 * 2 + 1, (kind, n_norms)  # 2 per block + final norm


def test_shared_phi_is_one_parameter():
    model = build_vit("mix_shared", depth=3)
    phis = {id(m.phi) for m in model.modules() if isinstance(m, MixtureNorm)}
    assert len(phis) == 1
    per_layer = build_vit("mix", depth=3)
    n_shared = sum(p.numel() for p in model.parameters())
    n_per = sum(p.numel() for p in per_layer.parameters())
    assert n_per - n_shared == 3 * (7 - 1)  # 7 norm layers, 3 logits each


def test_extra_params_per_layer():
    base = sum(p.numel() for p in build_vit("derf", depth=2).parameters())
    mix = sum(p.numel() for p in build_vit("mix", depth=2).parameters())
    assert mix - base == 3 * 5  # 3 logits x (2*2 + 1) norm layers


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
