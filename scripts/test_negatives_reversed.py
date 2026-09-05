#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Tests for cfg.negatives.mode == "reversed" (hycoclip.losses.entailment_loss
/ hycoclip_loss). CPU-only, no checkpoint or GPU needed.
"""
import math

import torch
from omegaconf import OmegaConf

from hycoclip import lorentz as L
from hycoclip.losses import DEFAULT_ENTAILMENT_CFG, MERU_GLOBAL_THRESH, aperture, entailment_loss, hycoclip_loss, get_targets

torch.manual_seed(0)


def _cfg(negatives_mode, **neg_overrides):
    return OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"negatives": {"mode": negatives_mode, **neg_overrides}})


def _fixed_batch(seed, batch_size=8, embed_dim=32, curv_init=1.0):
    g = torch.Generator().manual_seed(seed)
    curv = torch.tensor(curv_init)
    alpha = torch.tensor(embed_dim ** -0.5)

    def rand_feats(n):
        x = torch.randn(n, embed_dim, generator=g) * alpha
        return L.exp_map0(x, curv)

    image_feats = rand_feats(batch_size)
    text_feats = rand_feats(batch_size)
    box_image_feats = rand_feats(batch_size)
    box_text_feats = rand_feats(batch_size)
    all_image_feats = torch.cat([image_feats, rand_feats(batch_size)], dim=0)
    all_text_feats = torch.cat([text_feats, rand_feats(batch_size)], dim=0)
    scale = torch.tensor(10.0)
    return dict(
        image_feats=image_feats, text_feats=text_feats,
        box_image_feats=box_image_feats, box_text_feats=box_text_feats,
        all_image_feats=all_image_feats, all_text_feats=all_text_feats,
        _curv=curv, _rank=0, _scale=scale,
    )


# ---------------------------------------------------------------------------
# 1. lambda_neg == 0 => total loss bitwise identical to mode="none".
# ---------------------------------------------------------------------------

def test_negatives_zero_lambda_matches_none():
    batch = _fixed_batch(seed=1234)

    cfg_none = _cfg("none")
    # mode="reversed" but lambda_neg pinned to exactly 0 (and step=0, so the
    # ramp schedule would also give 0.0 -- both routes land on lambda_neg==0).
    cfg_reversed_zero = _cfg("reversed", gamma=0.1, lambda_neg=0.0, lambda_neg_warmup_frac=0.05)

    out_none = hycoclip_loss(**batch, entail_weight=0.2, entailment_cfg=cfg_none)
    out_reversed = hycoclip_loss(**batch, entail_weight=0.2, entailment_cfg=cfg_reversed_zero, step=0, total_steps=1000)

    assert "negatives_loss" in out_reversed["logging"], "reversed mode should compute (and log) L_neg even when lambda_neg=0"
    assert out_reversed["logging"]["lambda_neg"] == 0.0

    loss_none = out_none["loss"]
    loss_reversed = out_reversed["loss"]
    print(f"  [1] loss(mode=none)     = {loss_none.item():.10f}")
    print(f"      loss(reversed, l=0) = {loss_reversed.item():.10f}")
    assert torch.equal(loss_none, loss_reversed), (loss_none.item(), loss_reversed.item())
    # Also check every shared logging scalar is bitwise identical, not just the total.
    for key in out_none["logging"]:
        a, b = out_none["logging"][key], out_reversed["logging"][key]
        assert torch.equal(a, b) if torch.is_tensor(a) else a == b, (key, a, b)
    print("  [1] loss and every shared logging scalar are bitwise IDENTICAL between "
          "mode='none' and mode='reversed' with lambda_neg=0  OK")

    # Also check with a nonzero step (still lambda_neg=0.0, since it is
    # pinned explicitly rather than scheduled) -- must still match.
    out_reversed_step = hycoclip_loss(**batch, entail_weight=0.2, entailment_cfg=cfg_reversed_zero, step=500, total_steps=1000)
    assert torch.equal(loss_none, out_reversed_step["loss"])
    print("  [1b] still bitwise identical at step=500/1000 (lambda_neg pinned to 0 "
          "regardless of schedule position)  OK")


# ---------------------------------------------------------------------------
# 2. L_neg_A is zero when every child sits strictly outside the parent's
#    cone by more than gamma, and positive otherwise.
#
# Tested directly against the exact composition entailment_loss() uses
# internally for L_neg_A (aperture(child) + gamma - oxy_angle(child, parent)
# -> relu -> mean), rather than through the full 4-pair entailment_loss()
# call: that call's four pairs share tensors in a fixed pattern
# ((text,image), (box_text,box_image), (box_image,image), (box_text,text)),
# and it is not possible to position four independent points so that all
# four pairs simultaneously violate (pair 1 needs text "far" of image, pair
# 4 needs text "near" of box_text -- direct opposite constraints on the same
# tensor). The per-pair formula is what the spec describes ("for each
# entailment pair type with parent p and child ch"); this is that formula,
# called the same way entailment_loss() calls it, just on one pair.
# ---------------------------------------------------------------------------

def _neg_term(parent, child, curv, cfg, theta_max, gamma):
    """Exactly entailment_loss()'s L_neg_A composition for one pair."""
    return torch.clamp(
        aperture(child, curv, cfg.aperture, theta_max) + gamma
        - L.oxy_angle(child, parent, curv), min=0
    )


def test_negative_term_sign():
    curv = torch.tensor(1.0)
    embed_dim = 8
    gamma = 0.1
    cfg = _cfg("reversed", gamma=gamma, lambda_neg=1.0, lambda_neg_warmup_frac=1.0)
    theta_max = MERU_GLOBAL_THRESH  # same threshold entailment_loss() uses for this pair "type"

    g = torch.Generator().manual_seed(7)
    n = 64
    parent_dir = torch.randn(n, embed_dim, generator=g)
    parent_dir = parent_dir / parent_dir.norm(dim=-1, keepdim=True)

    # "Comfortably outside": push parent and child far apart along
    # near-antipodal directions from the origin, so the exterior angle
    # Xi(child, parent) is close to its max (~pi), comfortably above
    # aper(child) + gamma for any reasonable aperture.
    child_far_dir = -parent_dir + 0.01 * torch.randn(n, embed_dim, generator=g)
    child_far_dir = child_far_dir / child_far_dir.norm(dim=-1, keepdim=True)
    parent = L.exp_map0(parent_dir * 1.5, curv)
    child_far = L.exp_map0(child_far_dir * 1.5, curv)

    neg_far = _neg_term(parent, child_far, curv, cfg, theta_max, gamma)
    assert (neg_far == 0.0).all(), neg_far.max().item()
    print(f"  [2a] L_neg_A == 0.0 exactly for all {n} points when child sits far "
          f"outside parent's cone (angle near pi, well beyond aper+gamma={gamma})  OK")

    # "Parent inside child's cone" (the actual violation L_neg_A targets):
    # child close to the origin (=> wide aper(child), near pi/2) with parent
    # further out along child's OWN outward ray. Xi(child, parent) -- the
    # angle at child towards parent -- is then near 0 (parent continues
    # outward in child's own direction), so hinge = aper(child) + gamma - Xi
    # is comfortably positive. (This is the reverse radial ordering from a
    # true entailment pair, where the parent should be the one closer to
    # the origin -- that inversion is exactly the violation this term
    # should catch.)
    child_near_dir = parent_dir + 0.01 * torch.randn(n, embed_dim, generator=g)
    child_near_dir = child_near_dir / child_near_dir.norm(dim=-1, keepdim=True)
    child_near = L.exp_map0(child_near_dir * 0.3, curv)
    parent_far = L.exp_map0(parent_dir * 1.5, curv)

    neg_near = _neg_term(parent_far, child_near, curv, cfg, theta_max, gamma)
    assert (neg_near > 0.0).all(), neg_near.min().item()
    print(f"  [2b] L_neg_A > 0.0 for all {n} points when the parent sits inside "
          f"the child's cone (angle near 0, well under aper+gamma={gamma})  OK")

    # Sanity: the same formula, evaluated inside a real entailment_loss()
    # call (text_image pair), agrees with the standalone helper above --
    # i.e. this is genuinely the code entailment_loss() runs, not a
    # reimplementation. box_text/box_image are independent random points so
    # pairs 2-4 stay non-degenerate; only pair 1 (text_image) is asserted on.
    box_text = L.exp_map0(torch.randn(n, embed_dim, generator=g) * 0.2, curv)
    box_image = L.exp_map0(torch.randn(n, embed_dim, generator=g) * 0.2, curv)
    out = entailment_loss(
        text_feats=parent_far, image_feats=child_near,
        box_text_feats=box_text, box_image_feats=box_image,
        _curv=curv, cfg=cfg, step=0, total_steps=1,
    )
    assert torch.allclose(out["text_image_neg_loss"], neg_near.mean())
    print("  [2c] entailment_loss()'s text_image_neg_loss matches the standalone "
          "formula exactly on the same inputs  OK")


# ---------------------------------------------------------------------------
# Extra (not requested, but cheap and directly relevant): the "no inner
# clip" claim -- a negative strictly inside the cone must have a nonzero
# gradient w.r.t. both parent and child, unlike Ganea et al.'s published
# max(0, gamma - max(0, Xi - aper)) form.
# ---------------------------------------------------------------------------

def test_no_inner_clip_nonzero_gradient():
    curv = torch.tensor(1.0)
    embed_dim = 8
    gamma = 0.1
    cfg = _cfg("reversed", gamma=gamma, lambda_neg=1.0, lambda_neg_warmup_frac=1.0)
    theta_max = MERU_GLOBAL_THRESH

    # Same guaranteed-violation construction as test_negative_term_sign's
    # [2b]: child near the origin, parent further out along child's own
    # ray -- deep inside the cone (hinge comfortably > 0, not near the
    # relu's kink), so a zero gradient here can only mean an inner clip.
    g = torch.Generator().manual_seed(11)
    n = 16
    parent_dir = torch.randn(n, embed_dim, generator=g)
    parent_dir = parent_dir / parent_dir.norm(dim=-1, keepdim=True)
    parent_tangent = (parent_dir * 1.5).clone().requires_grad_(True)
    child_tangent = (parent_dir * 0.3 + 0.01 * torch.randn(n, embed_dim, generator=g)).requires_grad_(True)

    parent_h = L.exp_map0(parent_tangent, curv)
    child_h = L.exp_map0(child_tangent, curv)
    neg = _neg_term(parent_h, child_h, curv, cfg, theta_max, gamma)
    assert (neg > 0.0).all(), neg.min().item()  # confirm deep inside the cone, not at the kink
    neg.mean().backward()

    assert parent_tangent.grad.abs().sum().item() > 0, "parent grad is exactly zero -- looks like an inner-clip regression"
    assert child_tangent.grad.abs().sum().item() > 0, "child grad is exactly zero -- looks like an inner-clip regression"
    print(f"  [extra] negative deep inside the cone (min hinge={neg.min():.3f} > 0) still has "
          f"nonzero gradient (|d/dparent|={parent_tangent.grad.abs().sum():.3e}, "
          f"|d/dchild|={child_tangent.grad.abs().sum():.3e}) -- confirms the inner clip was "
          f"actually dropped  OK")


if __name__ == "__main__":
    print("running negatives.mode='reversed' tests:")
    test_negatives_zero_lambda_matches_none()
    test_negative_term_sign()
    test_no_inner_clip_nonzero_gradient()
    print("all tests passed")
