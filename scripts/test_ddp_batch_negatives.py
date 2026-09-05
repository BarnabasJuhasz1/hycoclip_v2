#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
2-process gloo (CPU) test for the negatives.mode == "batch" all-gather fix.
Compares PRE-FIX (local-only, square B x B, plain diagonal mask -- verbatim
reproduction of the code before this session's DDP fix) against POST-FIX
(hycoclip.losses.entailment_loss, all-gathered) at world_size=2, reporting:

  - L_pos value and gradient w.r.t. the 4 local encoder-output leaves, old vs new
  - L_neg value and gradient, old vs new (expected to differ: that's the fix)
  - L_CLIP value and gradient as a control (computed identically in both
    cases -- hycoclip_loss's own contrastive term was never touched)
  - whether the all-gather is differentiable (all_image_feats.requires_grad)
  - whether L_neg_B's per-anchor mean divides by local B or global B
"""
import os
import sys

import torch
import torch.multiprocessing as mp
import torch.nn as nn
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hycoclip import lorentz as L
from hycoclip.losses import DEFAULT_ENTAILMENT_CFG, aperture, entailment_loss, negative_slack
from hycoclip.utils.distributed import gather_across_processes


def old_batch_negative_term(p, ch, curv, cfg, theta_max):
    """Verbatim pre-fix _batch_negative_term: local-only square (B, B), plain
    torch.eye diagonal mask, no self_idx/all-gather."""
    B = p.shape[0]
    gamma = cfg.negatives.gamma
    slack = negative_slack("batch", p, ch, curv, cfg.aperture, theta_max)
    viol = torch.clamp(gamma - slack, min=0)
    cand_mask = ~torch.eye(B, dtype=torch.bool, device=p.device)
    denom = cand_mask.sum(dim=1).clamp(min=1)
    per_anchor = (viol * cand_mask).sum(dim=1) / denom
    return per_anchor.mean(), denom


def old_entailment_loss(text_feats, image_feats, box_text_feats, box_image_feats, curv, cfg,
                         global_theta=0.7, local_theta=1.2):
    """Verbatim pre-fix entailment_loss: positive block untouched (always
    local-only, unaffected by this session's fix either way), batch-negative
    block using old_batch_negative_term (local-only)."""
    _angle = L.oxy_angle(text_feats, image_feats, curv)
    _ap = aperture(text_feats, curv, cfg.aperture, global_theta)
    text_image_pos = torch.clamp(_angle - _ap, min=0).mean()

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, curv)
    _box_ap = aperture(box_text_feats, curv, cfg.aperture, global_theta)
    box_text_image_pos = torch.clamp(_box_angle - _box_ap, min=0).mean()

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, curv)
    _box_image_ap = aperture(box_image_feats, curv, cfg.aperture, local_theta)
    cross_image_pos = torch.clamp(_cross_image_angle - _box_image_ap, min=0).mean()

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, curv)
    _box_text_ap = aperture(box_text_feats, curv, cfg.aperture, local_theta)
    cross_text_pos = torch.clamp(_cross_text_angle - _box_text_ap, min=0).mean()

    L_pos = 0.5 * (text_image_pos + box_text_image_pos + cross_image_pos + cross_text_pos)

    ti_neg, ti_denom = old_batch_negative_term(text_feats, image_feats, curv, cfg, global_theta)
    bti_neg, _ = old_batch_negative_term(box_text_feats, box_image_feats, curv, cfg, global_theta)
    ci_neg, _ = old_batch_negative_term(box_image_feats, image_feats, curv, cfg, local_theta)
    ct_neg, _ = old_batch_negative_term(box_text_feats, text_feats, curv, cfg, local_theta)
    L_neg = ti_neg + bti_neg + ci_neg + ct_neg

    return L_pos, L_neg, ti_denom


def _leaf(rank, offset, B_local, D, curv):
    x = torch.randn(B_local, D, generator=torch.Generator().manual_seed(1000 + rank * 10 + offset)) * 0.3
    return L.exp_map0(x, curv).detach().requires_grad_(True)


def _grad_norm(grads):
    return sum(g.norm().item() ** 2 for g in grads if g is not None) ** 0.5


def _grad_diff_norm(grads_a, grads_b):
    return sum((a - b).norm().item() ** 2 for a, b in zip(grads_a, grads_b)) ** 0.5


def worker(rank, world_size, port, out_template):
    import torch.distributed as dist
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    curv = torch.tensor(1.0)
    B_local, D = 4, 8
    image_feats = _leaf(rank, 1, B_local, D, curv)
    text_feats = _leaf(rank, 2, B_local, D, curv)
    box_image_feats = _leaf(rank, 3, B_local, D, curv)
    box_text_feats = _leaf(rank, 4, B_local, D, curv)
    leaves = [image_feats, text_feats, box_image_feats, box_text_feats]

    cfg = OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"negatives": {"mode": "batch", "gamma": 0.1, "lambda_neg": 1.0}})

    # ---- OLD (pre-fix): local-only ----
    Lpos_old, Lneg_old, old_denom = old_entailment_loss(text_feats, image_feats, box_text_feats, box_image_feats, curv, cfg)
    grad_pos_old = torch.autograd.grad(Lpos_old, leaves, retain_graph=True, allow_unused=True)
    grad_neg_old = torch.autograd.grad(Lneg_old, leaves, retain_graph=True, allow_unused=True)

    # ---- NEW (post-fix): all-gathered ----
    all_image_feats = torch.cat(gather_across_processes(image_feats), dim=0)
    all_text_feats = torch.cat(gather_across_processes(text_feats), dim=0)
    all_box_image_feats = torch.cat(gather_across_processes(box_image_feats), dim=0)
    all_box_text_feats = torch.cat(gather_across_processes(box_text_feats), dim=0)

    out = entailment_loss(
        text_feats, image_feats, box_text_feats, box_image_feats, curv, cfg, step=0, total_steps=1,
        all_image_feats=all_image_feats, all_text_feats=all_text_feats,
        all_box_image_feats=all_box_image_feats, all_box_text_feats=all_box_text_feats, _rank=rank,
    )
    Lpos_new, Lneg_new = out["entailment_loss"], out["negatives_loss"]
    grad_pos_new = torch.autograd.grad(Lpos_new, leaves, retain_graph=True, allow_unused=True)
    grad_neg_new = torch.autograd.grad(Lneg_new, leaves, retain_graph=True, allow_unused=True)

    # ---- L_CLIP control: same formula hycoclip_loss uses, computed once
    # (identical code path regardless of the batch-negative fix). ----
    scale = torch.tensor(10.0)
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, curv)
    targets = torch.arange(B_local) + rank * B_local
    L_CLIP = 0.5 * (
        nn.functional.cross_entropy(scale * image_logits, targets)
        + nn.functional.cross_entropy(scale * text_logits, targets)
    )
    grad_clip = torch.autograd.grad(L_CLIP, [image_feats, text_feats], retain_graph=True, allow_unused=True)

    result = dict(
        rank=rank,
        Lpos_old=Lpos_old.item(), Lpos_new=Lpos_new.item(),
        Lpos_value_diff=abs(Lpos_old.item() - Lpos_new.item()),
        grad_pos_diff_norm=_grad_diff_norm(grad_pos_old, grad_pos_new),
        grad_pos_old_norm=_grad_norm(grad_pos_old),
        Lneg_old=Lneg_old.item(), Lneg_new=Lneg_new.item(),
        grad_neg_old_norm=_grad_norm(grad_neg_old),
        grad_neg_new_norm=_grad_norm(grad_neg_new),
        L_CLIP=L_CLIP.item(),
        grad_clip_norm=_grad_norm(grad_clip),
        all_image_feats_B=all_image_feats.shape[0],
        local_B=B_local,
        old_denom_max=old_denom.max().item(),  # local B - 1 in the old code
        all_gather_requires_grad=all_image_feats.requires_grad,
    )
    torch.save(result, out_template.format(rank=rank))
    dist.barrier()
    dist.destroy_process_group()


def main():
    world_size = 2
    port = 29511
    out_dir = "/scratch_local/claude-133410/-leonardo-scratch-fast-IscrC-TBSP-anja-repo-hycoclip-v2/43cec41a-c5f2-4028-908d-6b5b08c1c6d1/scratchpad"
    out_template = os.path.join(out_dir, "ddp_test_rank{rank}.pt")

    mp.spawn(worker, args=(world_size, port, out_template), nprocs=world_size, join=True)

    print(f"\n{'='*90}")
    print("2-process gloo test: negatives.mode='batch' pre-fix (local-only) vs post-fix (all-gathered)")
    print(f"{'='*90}")
    for r in range(world_size):
        res = torch.load(out_template.format(rank=r))
        print(f"\n--- rank {r} ---")
        print(f"  effective B (all_image_feats): {res['all_image_feats_B']} "
              f"(local B={res['local_B']}, world_size={world_size} -> expect {res['local_B']*world_size})")
        print(f"  all-gather differentiable (all_image_feats.requires_grad): {res['all_gather_requires_grad']}")
        print(f"  old code's per-anchor mean divisor (max): {res['old_denom_max']} "
              f"(local B - 1 = {res['local_B']-1} -> old code divides by LOCAL B)")
        print(f"  L_pos:  old={res['Lpos_old']:.10f}  new={res['Lpos_new']:.10f}  "
              f"abs diff={res['Lpos_value_diff']:.2e}")
        print(f"  grad(L_pos) w.r.t. encoder outputs: old_norm={res['grad_pos_old_norm']:.10f}  "
              f"diff_norm(old,new)={res['grad_pos_diff_norm']:.2e}")
        print(f"  L_neg:  old={res['Lneg_old']:.6f}  new={res['Lneg_new']:.6f}  "
              f"(expected to differ -- this IS the fix)")
        print(f"  grad(L_neg) norm: old={res['grad_neg_old_norm']:.6f}  new={res['grad_neg_new_norm']:.6f}")
        print(f"  L_CLIP (control, identical code both times): {res['L_CLIP']:.10f}  "
              f"grad_norm={res['grad_clip_norm']:.10f}")

    print(f"\n{'='*90}")


if __name__ == "__main__":
    main()
