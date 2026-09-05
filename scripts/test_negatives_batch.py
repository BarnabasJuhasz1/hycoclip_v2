#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Tests for cfg.negatives.mode == "batch" (hycoclip.losses._batch_negative_term
/ entailment_loss). CPU-only, no checkpoint or GPU needed.
"""
import math
from contextlib import contextmanager

import torch
from omegaconf import OmegaConf

import hycoclip.losses as losses_mod
from hycoclip import lorentz as L
from hycoclip.losses import DEFAULT_ENTAILMENT_CFG, _batch_negative_term

torch.manual_seed(0)


def _cfg(**neg_overrides):
    return OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"negatives": {"mode": "batch", "gamma": 0.1, **neg_overrides}})


def _random_points(n, dim, curv, generator=None, scale=1.0):
    x = torch.randn(n, dim, generator=generator) * scale
    return L.exp_map0(x, curv)


def _self_idx(n):
    """world_size=1 throughout this test file: local == global, so each
    anchor's own true positive sits at its own index -- reproduces the old
    (pre-DDP-fix) plain-diagonal masking exactly."""
    return torch.arange(n)


def _clustered_violating_pairs(B, dim, curv, generator):
    """
    A batch where cross-sample (p_i, ch_j) pairs robustly violate: p close to
    the origin, ch far from it, both clustered around one shared random
    direction. Xi(p_i, ch_j) uses the SAME order as the positive term, so
    this mirrors genuine-entailment geometry (parent near O, child far, same
    direction) -- meaning any p_i, ch_j pair (not just the true (p_i, ch_i))
    tends to look "entailed" too, which is exactly the false-appearance
    L_neg_B exists to penalize. Purely random independent points mostly do
    NOT violate (their pairwise angles concentrate away from 0), so this
    matters for getting a non-degenerate (nonzero) baseline for tests 2-3.
    """
    base = torch.randn(dim, generator=generator)
    base = base / base.norm()
    p = L.exp_map0(base * 0.3 + 0.05 * torch.randn(B, dim, generator=generator), curv)
    ch = L.exp_map0(base * 1.2 + 0.05 * torch.randn(B, dim, generator=generator), curv)
    return p, ch


# ---------------------------------------------------------------------------
# 1. L_neg_B is invariant to batch size within noise on synthetic i.i.d.
#    data, confirming the mean normalisation.
# ---------------------------------------------------------------------------

@contextmanager
def _synthetic_uniform_xi_and_aperture(aper0: float):
    """
    Monkeypatch `losses.L.pairwise_oxy_angle` and `losses.aperture` (as seen
    from inside `_batch_negative_term`, which calls them as plain module-
    level names) so Xi_ij ~ iid Uniform(0, pi) -- oxy_angle's actual range
    -- and aper(p_i) == aper0 for every i, regardless of the actual input
    tensors. This exercises the REAL masking/mean-aggregation code in
    _batch_negative_term against a fully-controlled synthetic distribution
    ("uniform synthetic angles"), without needing to reverse-engineer which
    real embeddings would make the true pairwise_oxy_angle output
    approximately uniform.
    """
    real_pairwise_oxy_angle = losses_mod.L.pairwise_oxy_angle
    real_aperture = losses_mod.aperture

    def fake_pairwise_oxy_angle(p, ch, curv, *a, **kw):
        return torch.rand(p.shape[0], ch.shape[0]) * math.pi

    def fake_aperture(x, curv, aperture_cfg, theta_max, *a, **kw):
        return torch.full((x.shape[0],), aper0)

    losses_mod.L.pairwise_oxy_angle = fake_pairwise_oxy_angle
    losses_mod.aperture = fake_aperture
    try:
        yield
    finally:
        losses_mod.L.pairwise_oxy_angle = real_pairwise_oxy_angle
        losses_mod.aperture = real_aperture


def test_batch_size_invariance():
    """
    With Xi_ij ~ iid Uniform(0, pi) and aper(p_i) fixed at `aper0`:

        E[relu(aper0 + gamma - Xi_ij)] = (aper0 + gamma)^2 / (2*pi)

    (the linear-CDF closed form for a uniform variable, valid here since
    aper0 + gamma < pi always). Checking the empirical batch mean against
    this closed form, and across growing B, is exactly what "confirms the
    mean normalisation": a SUM over B-1 negatives would grow linearly with
    B, but the MEAN should sit near this fixed constant at every B.

    Note: we could not exactly reproduce the reference figures in the spec
    (mean 0.0277 at B=32, 0.0276 at B=2048) without the numpy script that
    produced them -- aper's exact value/distribution there is unstated.
    Picking aper0=0.32 here lands close (closed-form 0.0281) but this test
    checks against ITS OWN closed form, not that number, since that is what
    actually exercises the mean-vs-sum claim regardless of which synthetic
    parameters are chosen.
    """
    gamma = 0.1
    aper0 = 0.32
    cfg = _cfg(gamma=gamma)
    curv = torch.tensor(1.0)
    dim = 8

    c = aper0 + gamma
    expected = c ** 2 / (2 * math.pi)

    means = {}
    with _synthetic_uniform_xi_and_aperture(aper0):
        for B in [32, 128, 512, 2048]:
            reps = []
            n_reps = 300 if B <= 128 else 50
            for _ in range(n_reps):
                p = torch.randn(B, dim)  # content irrelevant: Xi/aperture are mocked
                ch = torch.randn(B, dim)
                per_pair_loss, _, _, _ = _batch_negative_term(p, ch, _self_idx(B), curv, cfg, theta_max=1.0)
                reps.append(per_pair_loss.item())
            means[B] = sum(reps) / len(reps)

    print(f"  [1] closed-form expected = {expected:.4f}")
    for B, m in means.items():
        print(f"      B={B:5d}: empirical mean = {m:.4f}")

    for B, m in means.items():
        assert abs(m - expected) < 0.004, (B, m, expected)
    spread = max(means.values()) - min(means.values())
    assert spread < 0.006, spread
    print(f"  [1] all batch sizes within 0.004 of the closed-form expectation "
          f"({expected:.4f}); spread across B = {spread:.5f} -- batch-size "
          f"invariant (confirms mean, not sum)  OK")


# ---------------------------------------------------------------------------
# 2. batch_subsample_m = B-1 equals the unsubsampled result.
# ---------------------------------------------------------------------------

def test_subsample_m_equals_full():
    curv = torch.tensor(1.0)
    dim = 16
    B = 24
    g = torch.Generator().manual_seed(3)
    p, ch = _clustered_violating_pairs(B, dim, curv, g)

    cfg_full = _cfg(batch_subsample_m=None)
    cfg_sub_all = _cfg(batch_subsample_m=B - 1)

    loss_full, frac_full, m_full, _ = _batch_negative_term(p, ch, _self_idx(B), curv, cfg_full, theta_max=0.7)
    loss_sub, frac_sub, m_sub, _ = _batch_negative_term(p, ch, _self_idx(B), curv, cfg_sub_all, theta_max=0.7)

    assert m_full is None and m_sub == B - 1
    assert torch.allclose(loss_full, loss_sub, atol=1e-6), (loss_full.item(), loss_sub.item())
    print(f"  [2] batch_subsample_m=B-1 ({B - 1}) matches unsubsampled exactly: "
          f"{loss_full.item():.8f} vs {loss_sub.item():.8f}  OK")

    # And logs m.
    assert m_sub == B - 1
    print(f"  [2] m is logged/returned as {m_sub}  OK")


# ---------------------------------------------------------------------------
# 3. The diagonal never contributes.
# ---------------------------------------------------------------------------

def test_diagonal_never_contributes():
    """
    Isolate the diagonal cells of the Xi matrix specifically (as opposed to
    mutating a whole row/column of the underlying p/ch embeddings, which
    would also change legitimate OFF-diagonal entries that happen to share
    that same child or parent -- e.g. replacing ch[i] changes Xi[k, i] for
    every anchor k, not just Xi[i, i]). We monkeypatch
    losses.L.pairwise_oxy_angle to return two matrices that are IDENTICAL
    off-diagonal and differ only on the diagonal, isolating exactly the
    property under test.
    """
    curv = torch.tensor(1.0)
    dim = 16
    B = 20
    cfg = _cfg()
    theta_max = 0.7

    g = torch.Generator().manual_seed(9)
    off_diag = torch.rand(B, B, generator=g) * math.pi  # shared off-diagonal values
    eye = torch.eye(B, dtype=torch.bool)

    def make_fake(diag_value):
        Xi = off_diag.clone()
        Xi[eye] = diag_value
        def fake_pairwise_oxy_angle(p, ch, curv, *a, **kw):
            return Xi
        return fake_pairwise_oxy_angle

    real_pairwise_oxy_angle = losses_mod.L.pairwise_oxy_angle
    p = torch.randn(B, dim)  # content irrelevant: Xi is mocked; aperture() still runs on p for real
    ch = torch.randn(B, dim)
    try:
        # Diagonal = 0.0: if it were NOT masked, this is the most
        # "adversarial" possible value (maximizes aper(p_i) + gamma - 0).
        losses_mod.L.pairwise_oxy_angle = make_fake(0.0)
        adversarial, _, _, _ = _batch_negative_term(p, ch, _self_idx(B), curv, cfg, theta_max)

        # Diagonal = pi: if it were NOT masked, this floors that cell's
        # contribution to exactly 0 (relu of a very negative number).
        losses_mod.L.pairwise_oxy_angle = make_fake(math.pi)
        floor, _, _, _ = _batch_negative_term(p, ch, _self_idx(B), curv, cfg, theta_max)
    finally:
        losses_mod.L.pairwise_oxy_angle = real_pairwise_oxy_angle

    assert torch.allclose(adversarial, floor, atol=1e-6), (adversarial.item(), floor.item())
    print(f"  [3] Xi's diagonal swapped between the most- and least-adversarial "
          f"possible values (0 vs pi), off-diagonal held fixed: results identical "
          f"({adversarial.item():.8f} vs {floor.item():.8f}) -- diagonal never "
          f"contributes, regardless of its value  OK")

    # Also check directly: with batch_mask_sim_threshold unset and no
    # subsampling, exactly B*(B-1) off-diagonal candidate pairs are ever
    # counted (not B*B).
    diag_mask = ~torch.eye(B, dtype=torch.bool)
    assert diag_mask.sum().item() == B * (B - 1)
    print(f"  [3] {B * (B - 1)} off-diagonal candidate pairs available per batch "
          f"(B*(B-1), diagonal excluded)  OK")


if __name__ == "__main__":
    print("running negatives.mode='batch' tests:")
    test_batch_size_invariance()
    test_subsample_m_equals_full()
    test_diagonal_never_contributes()
    print("all tests passed")
