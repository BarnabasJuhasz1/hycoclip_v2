"""
Test (a): the refactored hycoclip_loss must match the pre-refactor formula
to 1e-6 on a fixed random batch with a fixed seed.

The pre-refactor formula is reproduced verbatim here (copied from the
original hycoclip/losses.py::hycoclip_loss body before the refactor) as an
independent reference -- it does not import anything from the refactored code
except lorentz.py (L.pairwise_dist, L.oxy_angle, L.half_aperture), which was
NOT touched by the refactor.
"""

import torch
import torch.nn as nn
from hycoclip import lorentz as L
from hycoclip.losses import hycoclip_loss, get_targets


def reference_hycoclip_loss(image_feats, text_feats, box_image_feats, box_text_feats,
                             all_image_feats, all_text_feats, _curv, _rank, _scale,
                             entail_weight=1.0):
    """Verbatim pre-refactor implementation."""
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = 0.25 * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
        + nn.functional.cross_entropy(_scale * box_image_logits, targets)
        + nn.functional.cross_entropy(_scale * box_text_logits, targets)
    )

    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    _global_aperture_thresh = 0.7
    _local_aperture_thresh = 1.2

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    entailment_loss = 0.5 * (
        text_image_entailment_loss
        + box_text_image_entailment_loss
        + cross_image_entailment_loss
        + cross_text_entailment_loss
    )

    loss = contrastive_loss
    loss = loss + entail_weight * entailment_loss

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }


def make_fixed_batch(seed=0, batch_size=8, curv_init=1.0):
    g = torch.Generator().manual_seed(seed)
    embed_dim = 32
    curv = torch.tensor(curv_init)
    alpha = torch.tensor(embed_dim ** -0.5)

    def rand_feats(n):
        x = torch.randn(n, embed_dim, generator=g) * alpha
        return L.exp_map0(x, curv)

    image_feats = rand_feats(batch_size)
    text_feats = rand_feats(batch_size)
    box_image_feats = rand_feats(batch_size)
    box_text_feats = rand_feats(batch_size)
    all_image_feats = rand_feats(batch_size * 2)  # simulate multi-GPU gather
    all_text_feats = rand_feats(batch_size * 2)
    # make sure this rank's own feats are present among the "all" tensors,
    # like dist.gather_across_processes + torch.cat would produce
    all_image_feats = torch.cat([image_feats, all_image_feats[batch_size:]], dim=0)
    all_text_feats = torch.cat([text_feats, all_text_feats[batch_size:]], dim=0)

    scale = torch.tensor(10.0)
    return dict(
        image_feats=image_feats, text_feats=text_feats,
        box_image_feats=box_image_feats, box_text_feats=box_text_feats,
        all_image_feats=all_image_feats, all_text_feats=all_text_feats,
        _curv=curv, _rank=0, _scale=scale,
    )


def main():
    torch.manual_seed(0)
    batch = make_fixed_batch(seed=1234)

    ref = reference_hycoclip_loss(**batch, entail_weight=0.2)
    new = hycoclip_loss(**batch, entail_weight=0.2)  # entailment_cfg=None -> defaults

    print(f"{'key':32s} {'reference':>18s} {'refactored':>18s} {'abs diff':>12s}")
    all_ok = True
    for key in ["loss"]:
        r, n = ref[key].item(), new[key].item()
        diff = abs(r - n)
        all_ok &= diff < 1e-6
        print(f"{key:32s} {r:18.10f} {n:18.10f} {diff:12.2e}")

    for key in ref["logging"]:
        r = ref["logging"][key]
        n = new["logging"][key]
        if not torch.is_tensor(r):
            continue
        r, n = r.item(), n.item()
        diff = abs(r - n)
        all_ok &= diff < 1e-6
        print(f"{key:32s} {r:18.10f} {n:18.10f} {diff:12.2e}")

    print()
    print("RESULT:", "PASS (all diffs < 1e-6)" if all_ok else "FAIL")
    assert all_ok


if __name__ == "__main__":
    main()
