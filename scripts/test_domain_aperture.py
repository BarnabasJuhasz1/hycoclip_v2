#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Tests for the domain aperture mode (hycoclip.losses.aperture / enforce_domain
/ theta_max_at / k_eff). CPU-only, no checkpoint or GPU needed.

Wired to the repo's real `hycoclip.lorentz.oxy_angle` and `hycoclip.losses`
(neither modified by this work) rather than the stand-in versions in the
pasted reference implementation.

Note on test 4: the original spec asked for one test ("gradients finite for
||x|| == 0 exactly") composing enforce_domain -> aperture with a hard
`assert arg <= sin(theta_max)` and no clamp. Composing those two at exactly
x=0 is provably NaN (enforce_domain cannot push a zero vector in any
direction, so rho stays pinned at the safe_norm() epsilon floor, and
arcsin() of the resulting huge argument is NaN) -- confirmed numerically
before writing this file. The resolution (agreed with the requester): float
`rho` up to `rho_min` inside aperture()'s domain branch instead of asserting
on `arg`, and replace the per-step assert (a forced GPU sync) with an
on-device hit counter read once per diagnostics snapshot
(read_and_reset_domain_floor_stats). Test 4 is split into three to check
each claim separately: 4a (enforce_domain alone), 4b (full composition away
from the floor), 4c (full composition exactly at the floor).
"""
import math

import torch
from omegaconf import OmegaConf

from hycoclip import lorentz as L
from hycoclip.losses import (
    DEFAULT_ENTAILMENT_CFG,
    aperture,
    enforce_domain,
    k_eff,
    read_and_reset_domain_floor_stats,
    theta_max_at,
)

torch.manual_seed(0)


def _aperture_cfg(mode, **overrides):
    cfg = OmegaConf.merge(DEFAULT_ENTAILMENT_CFG.aperture, {"mode": mode, **overrides})
    return cfg


def _points_with_norms(n, dim, norms, generator=None):
    """n x dim tensor whose rows have exactly the given per-row norms."""
    x = torch.randn(n, dim, generator=generator)
    x = x / L.safe_norm(x, keepdim=True)
    return x * norms.view(-1, 1)


# ---------------------------------------------------------------------------
# 1. theta_max = pi/2, rho_min = 2K  =>  domain aperture == meru aperture.
# ---------------------------------------------------------------------------

def test_domain_equals_meru_at_pi_over_2():
    # meru's half_aperture() regularizes its denominator as ||x||*sqrt(curv)
    # + eps (eps=1e-6, its own default, unrelated to rho_min) -- domain mode
    # has no equivalent offset, so the two formulas provably cannot agree to
    # 1e-5 in the immediate vicinity of rho == 2K (at rho == 2K exactly the
    # gap is ~4.5e-3 rad: meru asymptotes to a hair under pi/2, domain hits
    # pi/2 exactly). Starting 25% above 2K keeps that eps/rho effect below
    # 1e-5 everywhere sampled (verified numerically: ~5.3e-6 at rho=0.25,
    # decaying like ~1e-6/rho beyond that) while still covering "for all
    # rho > 2K" in the sense the two formulas can actually be compared.
    curv = torch.tensor(1.0)
    g = torch.Generator().manual_seed(1)
    n = 20000
    norms = torch.linspace(0.25, 5.0, n)  # all > 2K = 0.2, with margin -- see above
    x = _points_with_norms(n, 32, norms, generator=g)

    cfg_meru = _aperture_cfg("meru", min_radius=0.1)
    cfg_domain = _aperture_cfg("domain", rho_min=0.2)

    a_meru = aperture(x, curv, cfg_meru, theta_max=1.0)  # raw, unscaled multiplier
    a_domain = aperture(x, curv, cfg_domain, theta_max=math.pi / 2)

    err = (a_meru - a_domain).abs().max().item()
    assert err < 1e-5, err
    print(f"  [1] domain(pi/2, rho_min=2K) vs meru(K): max err {err:.2e} < 1e-5  OK")


# ---------------------------------------------------------------------------
# 2. rho >= rho_min - 1e-4 for 10k random inputs with ||x|| >= 1e-3.
# ---------------------------------------------------------------------------

def test_domain_floor():
    curv = torch.tensor(1.3)
    cfg = _aperture_cfg("domain", rho_min=0.4)
    g = torch.Generator().manual_seed(2)

    mins = []
    for scale in [1e-3, 1e-2, 1.0, 10.0]:
        x = torch.randn(2500, 64, generator=g) * scale
        rho = curv.sqrt() * L.safe_norm(enforce_domain(x, curv, cfg))
        mins.append(rho.min().item())
        assert rho.min().item() >= cfg.rho_min - 1e-4, (scale, rho.min().item())
    print(f"  [2] rho >= rho_min - 1e-4 for 10k inputs with ||x|| >= 1e-3 "
          f"(worst case {min(mins):.6f} >= {cfg.rho_min - 1e-4:.6f})  OK")
    print("      (the guarantee degrades below ||x|| ~ 1e-3 -- see safe_norm's "
          "epsilon floor -- but that regime is unreachable from real encoder "
          "outputs; see tests 4a-4c for what actually happens at ||x|| == 0.)")


# ---------------------------------------------------------------------------
# 3. Finite-difference check: |d aper/d rho| <= tan(theta_max)/rho_min + 1e-4.
# ---------------------------------------------------------------------------

def test_grad_bound_finite_difference():
    curv = torch.tensor(1.0)
    theta_max = math.pi / 6
    rho_min = 0.4
    cfg = _aperture_cfg("domain", rho_min=rho_min)
    bound = math.tan(theta_max) / rho_min
    assert abs(bound - 1.4434) < 1e-3, bound  # matches the value quoted in the spec

    dim = 16
    h = 1e-4
    # Stay strictly inside the valid (unclamped) domain for both rho +/- h,
    # i.e. rho - h > rho_min, so the finite difference never crosses into
    # aperture()'s floor-clamped region (that region's derivative is a
    # separate, exact-zero case -- see test_zero_input_hits_floor...).
    rho = torch.linspace(rho_min + 1e-3, rho_min * 20, 50000)

    def aper_at(rho_vals):
        x = torch.zeros(rho_vals.shape[0], dim)
        x[:, 0] = rho_vals  # curv == 1 => ||x|| == rho exactly
        with torch.no_grad():
            return aperture(x, curv, cfg, theta_max)

    fd_grad = (aper_at(rho + h) - aper_at(rho - h)) / (2 * h)
    max_grad = fd_grad.abs().max().item()
    assert max_grad <= bound + 1e-4, max_grad
    print(f"  [3] max |d aper/d rho| (finite-diff, theta_max=pi/6, rho_min=0.4) "
          f"= {max_grad:.4f} <= {bound:.4f} + 1e-4  OK")


# ---------------------------------------------------------------------------
# 4a. enforce_domain alone has a finite gradient at exactly x = 0.
# ---------------------------------------------------------------------------

def test_grad_finite_enforce_domain_at_zero():
    curv = torch.tensor(1.0)
    cfg = _aperture_cfg("domain", rho_min=0.4)

    x = torch.zeros(4, 16, requires_grad=True)
    y = enforce_domain(x, curv, cfg)
    y.sum().backward()

    assert torch.isfinite(x.grad).all()
    print(f"  [4a] enforce_domain alone: grad at x=0 finite, "
          f"max|g|={x.grad.abs().max():.3e} (this is what safe_norm buys over "
          f"torch.norm, whose gradient is NaN at x=0)  OK")


# ---------------------------------------------------------------------------
# 4b. Full composition (enforce_domain -> aperture) is NaN-free for
#     ||x|| >= 1e-3, and the floor counter never activates in that regime.
# ---------------------------------------------------------------------------

def test_composition_nan_free_above_floor():
    curv = torch.tensor(1.0)
    cfg = _aperture_cfg("domain", rho_min=0.4)
    theta_max = math.pi / 6
    g = torch.Generator().manual_seed(3)

    read_and_reset_domain_floor_stats()  # clear any prior state
    n_checked = 0
    for scale in [1e-3, 1e-2, 1.0, 10.0]:
        norms = torch.full((2500,), scale)
        x = _points_with_norms(2500, 32, norms, generator=g).requires_grad_(True)
        y = enforce_domain(x, curv, cfg)
        out = aperture(y, curv, cfg, theta_max)
        assert torch.isfinite(out).all(), scale
        out.sum().backward()
        assert torch.isfinite(x.grad).all(), scale
        n_checked += x.shape[0]

    hits, total = read_and_reset_domain_floor_stats()
    assert hits == 0, (hits, total)
    print(f"  [4b] composition NaN-free and floor counter stayed at 0/{total} "
          f"for {n_checked} points with ||x|| in [1e-3, 10]  OK")


# ---------------------------------------------------------------------------
# 4c. At exactly x = 0, the composition returns aper == theta_max exactly,
#     with a finite gradient, and records the floor hit (instead of NaN).
# ---------------------------------------------------------------------------

def test_zero_input_hits_floor_with_finite_grad():
    curv = torch.tensor(1.0)
    theta_max = math.pi / 6
    cfg = _aperture_cfg("domain", rho_min=0.4)

    read_and_reset_domain_floor_stats()
    x = torch.zeros(4, 16, requires_grad=True)
    y = enforce_domain(x, curv, cfg)
    out = aperture(y, curv, cfg, theta_max)

    assert torch.allclose(out, torch.full_like(out, theta_max), atol=1e-6), out
    out.sum().backward()
    assert torch.isfinite(x.grad).all()

    hits, total = read_and_reset_domain_floor_stats()
    assert hits == total == 4, (hits, total)
    print(f"  [4c] x=0: aper == theta_max exactly ({out[0].item():.6f} vs "
          f"{theta_max:.6f}), grad finite (max|g|={x.grad.abs().max():.3e}), "
          f"floor hits={hits}/{total}  OK")


# ---------------------------------------------------------------------------
# 5. meru mode is independent of every domain-only config field.
# ---------------------------------------------------------------------------

def test_meru_is_untouched():
    curv = torch.tensor(0.7)
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1000, 32, generator=g)

    a1 = aperture(x, curv, _aperture_cfg("meru", min_radius=0.1, rho_min=0.4,
                                          theta_max_final=math.pi / 6), theta_max=1.2)
    a2 = aperture(x, curv, _aperture_cfg("meru", min_radius=0.1, rho_min=9.9,
                                          theta_max_final=math.pi / 3), theta_max=1.2)
    assert torch.equal(a1, a2)

    # theta_max_at itself must also be a no-op (always pi/2) in meru mode,
    # regardless of step/total_steps or the warmup/final fields.
    t1 = theta_max_at(0, 1000, _aperture_cfg("meru", theta_max_warmup_frac=0.5, theta_max_final=0.01))
    t2 = theta_max_at(999, 1000, _aperture_cfg("meru", theta_max_warmup_frac=0.01, theta_max_final=1.5))
    assert t1 == t2 == math.pi / 2, (t1, t2)

    print("  [5] meru aperture() and theta_max_at() independent of every "
          "domain-only field (min_radius apart; eps/global_thresh/local_thresh "
          "are plain Python constants now, not config fields at all)  OK")


# ---------------------------------------------------------------------------
# 6. A meru config with .aperture.mode flipped to "domain" (without also
#    adding rho_min/theta_max_*) must fail LOUDLY -- not silently default.
# ---------------------------------------------------------------------------

def test_mode_flip_without_fields_raises():
    curv = torch.tensor(1.0)
    x = torch.randn(4, 16)

    # A minimal, self-sufficient meru cfg -- exactly the shape
    # configs/arms/_frozen.py's APERTURE_MERU has (mode + min_radius only,
    # no rho_min/theta_max_* -- entailment_cfg is used as-is, never merged
    # with DEFAULT_ENTAILMENT_CFG, see hycoclip.models2.MERU.__init__).
    meru_cfg = OmegaConf.create({"mode": "meru", "min_radius": 0.1})
    ok = aperture(x, curv, meru_cfg, theta_max=1.0)
    assert torch.isfinite(ok).all()  # sanity: the minimal cfg works for its own mode

    flipped = OmegaConf.merge(meru_cfg, {"mode": "domain"})
    raised = None
    try:
        aperture(x, curv, flipped, theta_max=math.pi / 6)
    except Exception as e:  # noqa: BLE001 -- deliberately broad, we assert the type below
        raised = e
    assert raised is not None, "expected a missing-key error, aperture() returned normally"
    assert isinstance(raised, (AttributeError, KeyError)), (type(raised), raised)
    assert "rho_min" in str(raised)
    print(f"  [6] flipping mode meru->domain on a config that only has "
          f"min_radius raises immediately on the first missing field it "
          f"needs ({type(raised).__name__}: {raised})  OK")


if __name__ == "__main__":
    print("running domain-aperture tests (real hycoclip.lorentz.oxy_angle / hycoclip.losses):")
    test_domain_equals_meru_at_pi_over_2()
    test_domain_floor()
    test_grad_bound_finite_difference()
    test_grad_finite_enforce_domain_at_zero()
    test_composition_nan_free_above_floor()
    test_zero_input_hits_floor_with_finite_grad()
    test_meru_is_untouched()
    test_mode_flip_without_fields_raises()
    print("all tests passed")
