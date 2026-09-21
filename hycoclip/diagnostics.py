#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Diagnostics for HyCoCLIP-style hyperbolic entailment training: per-entity
radius/aperture statistics and per-pair entailment-cone statistics, computed
on a held-out batch. Meant to be called periodically during training (see
`scripts/train2.py`) and by the standalone `scripts/diagnose_checkpoint.py`.

Does not modify `oxy_angle`, any distance function, or the entailment loss
itself -- it only *reads* model outputs and reuses the existing `aperture()`
and `DEFAULT_ENTAILMENT_CFG` from `hycoclip.losses`.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from hycoclip import lorentz as L
from hycoclip.losses import (
    aperture, hycoclip_loss, k_eff, negative_slack, read_and_reset_domain_floor_stats,
    resolve_pair_gamma, theta_max_at, DEFAULT_ENTAILMENT_CFG, MERU_THRESH_BY_KIND,
)

# The four entities every HyCoCLIP batch produces, named as requested.
ENTITY_TYPES: tuple[str, ...] = ("image", "image_box", "text", "text_box")

# The four parent -> child entailment pairs used by `hycoclip_loss`, i.e.
# (pair name, parent entity, child entity, which aperture threshold applies).
PAIR_TYPES: tuple[tuple[str, str, str, str], ...] = (
    ("text_image", "text", "image", "global_thresh"),
    ("box_text_image", "text_box", "image_box", "global_thresh"),
    ("cross_image", "image_box", "image", "local_thresh"),
    ("cross_text", "text_box", "text", "local_thresh"),
)

RAD2DEG = 180.0 / math.pi


def _percentiles(x: torch.Tensor, ps=(5, 50, 95)) -> list[float]:
    q = torch.tensor([p / 100.0 for p in ps], dtype=torch.float64)
    return torch.quantile(x.double(), q).tolist()


def rho_from_hyperboloid(y: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
    """
    Hyperbolic radius rho = sqrt(curv) * ||x_space||, where `x_space` is the
    tangent-space vector AFTER alpha scaling and BEFORE expmap0. `log_map0` is
    the exact inverse of `exp_map0`, so recovering `x_space` from the
    post-projection hyperboloid point `y` (the actual model output) via
    `log_map0(y, curv)` is mathematically identical to hooking the
    pre-expmap0 tensor inside `encode_image`/`encode_text` -- this avoids
    touching model internals.
    """
    x_space = L.log_map0(y, curv)
    return curv.sqrt() * x_space.norm(dim=-1)


def saturation_fraction(rho: torch.Tensor, cfg: DictConfig) -> float:
    """
    Fraction of points inside the aperture's "undefined" neighborhood of the
    hyperboloid vertex, per `cfg.aperture.mode`:
      - "meru":   rho <= 2 * K, where K == cfg.aperture.min_radius (this
                  repo's own name for that hyperparameter, see the
                  `*_smaller_K` / `*_very_small_K` loss variants).
      - "domain": rho <= 1.01 * cfg.aperture.rho_min. Distinct from (and
                  looser than) the hard floor `enforce_domain`/`aperture()`
                  themselves enforce at exactly `rho_min` -- this flags
                  points training near that floor, not just at it.
    """
    mode = cfg.aperture.mode
    if mode == "meru":
        thresh = 2.0 * cfg.aperture.min_radius
    elif mode == "domain":
        # cfg.aperture.rho_min is guaranteed present in this branch (domain
        # mode's own field, never optional) -- cfg.aperture.get("rho_min",
        # cfg.aperture.min_radius) used to sit here, but a dict's .get()
        # evaluates its default argument eagerly regardless of whether the
        # key is missing, so it read cfg.aperture.min_radius (a meru-only
        # field, absent by design in domain mode -- see
        # entailment_cfg_field_usage) unconditionally and crashed with
        # ConfigAttributeError on every domain-mode arm.
        thresh = 1.01 * cfg.aperture.rho_min
    else:
        raise ValueError(f"Unknown aperture cfg.mode: {mode!r}")
    return (rho <= thresh).float().mean().item()


def entity_stats(
    y: torch.Tensor, curv: torch.Tensor, cfg: DictConfig, domain_theta_max: float | None = None,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """
    Per-entity diagnostics for a batch of hyperboloid space components `y`.

    Args:
        domain_theta_max: Only used when `cfg.aperture.mode == "domain"` --
            the schedule's current angle (from `theta_max_at`). Domain mode
            has no "unscaled" aperture the way meru mode's `theta_max=1.0`
            multiplier gives one, so the entity-level aperture reported here
            is whatever the model is actually capping pairs at right now.

    Returns:
        (summary_dict, rho, aperture_radians) -- the raw tensors are kept
        separate from the JSON-serializable summary so callers can histogram
        them.
    """
    rho = rho_from_hyperboloid(y, curv)
    if cfg.aperture.mode == "meru":
        ap_rad = aperture(y, curv, cfg.aperture, theta_max=1.0)  # raw half-aperture, unthresholded
    else:
        ap_rad = aperture(y, curv, cfg.aperture, theta_max=domain_theta_max)
    ap_deg = ap_rad * RAD2DEG

    rho_p5, rho_p50, rho_p95 = _percentiles(rho)
    ap_p5, ap_p50, ap_p95 = _percentiles(ap_deg)

    summary = {
        "n": y.shape[0],
        "rho_mean": rho.mean().item(),
        "rho_std": rho.std(unbiased=False).item(),
        "rho_p5": rho_p5,
        "rho_p50": rho_p50,
        "rho_p95": rho_p95,
        "aperture_deg_mean": ap_deg.mean().item(),
        "aperture_deg_p5": ap_p5,
        "aperture_deg_p50": ap_p50,
        "aperture_deg_p95": ap_p95,
        "aper_spread_deg": ap_p95 - ap_p5,
        "saturation_frac": saturation_fraction(rho, cfg),
    }
    return summary, rho, ap_rad


def pair_stats(
    parent_y: torch.Tensor, child_y: torch.Tensor, curv: torch.Tensor, cfg: DictConfig,
    theta_max: float, generator: torch.Generator, pair_name: str | None = None,
) -> dict:
    """
    Per-pair-type entailment diagnostics for TRUE (parent, child) pairs
    aligned by batch index, using the same `aperture()` threshold the
    training loss applies to this pair type.

    `pair_name` (one of `hycoclip.losses.NEG_PAIR_TYPES`) selects the
    per-pair `negatives.gamma` when that field is a mapping; with the scalar
    form it is unused. When this pair type's negative term is disabled
    (per-pair gamma is `None`), `active_hinge_frac_neg` is `None` and
    `neg_term_disabled` is `True`.
    """
    angle = L.oxy_angle(parent_y, child_y, curv)
    ap = aperture(parent_y, curv, cfg.aperture, theta_max)
    hinge = angle - ap

    active_hinge_frac_pos = (hinge > 0).float().mean().item()
    satisfaction_rate_true = (hinge <= 0).float().mean().item()

    # Random-pairing baseline: shuffle the child within the batch. Aperture
    # only depends on the parent, so it is reused unchanged.
    perm = torch.randperm(child_y.shape[0], generator=generator)
    angle_rand = L.oxy_angle(parent_y, child_y[perm], curv)
    hinge_rand = angle_rand - ap
    satisfaction_rate_random = (hinge_rand <= 0).float().mean().item()

    rho_parent = rho_from_hyperboloid(parent_y, curv)
    rho_child = rho_from_hyperboloid(child_y, curv)
    radial_ordering_accuracy = (rho_parent < rho_child).float().mean().item()
    median_radial_gap = (rho_child - rho_parent).median().item()

    negatives_enabled = cfg.negatives.mode != "none"
    active_hinge_frac_neg = None
    neg_term_disabled = False
    if negatives_enabled:
        # Realized negative-active fraction at this snapshot's gamma: how
        # much of the negative term is actually contributing gradient right
        # now, as opposed to sitting past the hinge with zero gradient.
        # Expected trajectory over training: starts high (most pairs sit at
        # slack ~ 0 early on) and falls as radii separate -- a falling
        # active fraction is the negative term doing its job, not a bug.
        gamma = resolve_pair_gamma(cfg.negatives, pair_name) if pair_name is not None else cfg.negatives.gamma
        if gamma is None:
            # per-pair gamma == null: this pair type's negative term is off.
            neg_term_disabled = True
        elif cfg.negatives.mode == "reversed":
            slack = negative_slack("reversed", parent_y, child_y, curv, cfg.aperture, theta_max)
            active_hinge_frac_neg = (slack < gamma).float().mean().item()
        elif cfg.negatives.mode == "batch":
            slack = negative_slack("batch", parent_y, child_y, curv, cfg.aperture, theta_max)
            off_diag = ~torch.eye(parent_y.shape[0], dtype=torch.bool, device=parent_y.device)
            active_hinge_frac_neg = (slack[off_diag] < gamma).float().mean().item()
        else:
            raise ValueError(f"Unknown negatives.mode: {cfg.negatives.mode!r}")

    return {
        "n_pairs": parent_y.shape[0],
        "active_hinge_frac_pos": active_hinge_frac_pos,
        "active_hinge_frac_neg": active_hinge_frac_neg,
        "negatives_enabled": negatives_enabled,
        "neg_term_disabled": neg_term_disabled,
        "satisfaction_rate_true": satisfaction_rate_true,
        "satisfaction_rate_random": satisfaction_rate_random,
        "radial_ordering_accuracy": radial_ordering_accuracy,
        "median_radial_gap": median_radial_gap,
    }


@torch.inference_mode()
def run_diagnostics(
    model,
    batches: Sequence[dict],
    tokenizer,
    device: torch.device,
    entail_weight: float,
    cfg: DictConfig = DEFAULT_ENTAILMENT_CFG,
    seed: int = 0,
    step: int = 0,
    total_steps: int = 1,
) -> tuple[dict, dict]:
    """
    Run entailment-cone diagnostics over a held-out set of batches.

    Args:
        model: A HyCoCLIP model (in eval mode), already on `device`.
        batches: Iterable of dataloader batches, each a dict with keys
            "image", "text", "box_image", "box_text" (as produced by
            `GroundedDatasetTarMapper` / `ImageTextWebDataset`).
        tokenizer: `hycoclip.tokenizer.Tokenizer` instance.
        entail_weight: Same weight used at training time (only affects the
            logged `L_pos` interpretation, not its raw value).
        cfg: Entailment cfg (`aperture.*`, `negatives.*`); defaults reproduce
            the checkpoint's training-time behaviour.
        step, total_steps: Current / total training steps. Only matter when
            `cfg.aperture.mode == "domain"` (drive the `theta_max` anneal,
            and hence this snapshot's `K_eff`); ignored in meru mode.

    Returns:
        (summary, raw) -- `summary` is JSON-serializable (nested dict of
        python floats/ints); `raw` holds per-entity torch tensors
        (`rho`, `aperture_rad`) for histogram plotting.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)

    # Read-and-reset first, so this snapshot's count reflects domain-floor
    # activations accumulated during actual training since the last read --
    # not diluted by the aperture() calls this function is about to make on
    # its own held-out batch (those start a fresh count for the next read).
    domain_floor_hits, domain_floor_total = read_and_reset_domain_floor_stats()

    feats_by_entity = {k: [] for k in ENTITY_TYPES}
    contrastive_losses, entailment_losses = [], []

    curv = model.curv.exp()
    scale = model.logit_scale.exp()
    domain_theta_max = theta_max_at(step, total_steps, cfg.aperture) if cfg.aperture.mode == "domain" else None

    for batch in batches:
        tokens = tokenizer(batch["text"])
        box_tokens = tokenizer(batch["box_text"])

        image_feats = model.encode_image(batch["image"].to(device), project=True)
        text_feats = model.encode_text(tokens, project=True)
        box_image_feats = model.encode_image(batch["box_image"].to(device), project=True)
        box_text_feats = model.encode_text(box_tokens, project=True)

        feats_by_entity["image"].append(image_feats)
        feats_by_entity["text"].append(text_feats)
        feats_by_entity["image_box"].append(box_image_feats)
        feats_by_entity["text_box"].append(box_text_feats)

        # Single-process: "all" features are just this batch's own features,
        # matching `dist.gather_across_processes` with world_size == 1.
        out = hycoclip_loss(
            image_feats, text_feats, box_image_feats, box_text_feats,
            image_feats, text_feats, curv, 0, scale,
            entail_weight=entail_weight, entailment_cfg=cfg,
            step=step, total_steps=total_steps,
            all_box_image_feats=box_image_feats, all_box_text_feats=box_text_feats,
        )
        contrastive_losses.append(out["logging"]["contrastive_loss"].item())
        entailment_losses.append(out["logging"]["entailment_loss"].item())

    feats = {k: torch.cat(v, dim=0) for k, v in feats_by_entity.items()}

    entity_summary, raw = {}, {}
    for name in ENTITY_TYPES:
        stats, rho, ap_rad = entity_stats(feats[name], curv, cfg, domain_theta_max)
        entity_summary[name] = stats
        raw[name] = {"rho": rho, "aperture_rad": ap_rad}

    pair_summary = {}
    for pair_name, parent_key, child_key, thresh_field in PAIR_TYPES:
        # Domain mode has no global/local distinction: one annealed angle
        # caps every pair type (mirrors hycoclip.losses.entailment_loss).
        theta_max = domain_theta_max if cfg.aperture.mode == "domain" else MERU_THRESH_BY_KIND[thresh_field]
        pair_summary[pair_name] = pair_stats(
            feats[parent_key], feats[child_key], curv, cfg, theta_max, generator, pair_name=pair_name
        )

    global_summary = {
        "curv": curv.item(),
        "L_CLIP": sum(contrastive_losses) / len(contrastive_losses),
        "L_pos": sum(entailment_losses) / len(entailment_losses),
        # Negative term does not exist while cfg.negatives.mode == "none";
        # kept as an explicit third scalar (never folded into a "total") so
        # it stays visible once a negatives mode is implemented.
        "L_neg": 0.0 if cfg.negatives.mode == "none" else None,
    }
    if cfg.aperture.mode == "domain":
        global_summary["theta_max"] = domain_theta_max
        global_summary["K_eff"] = k_eff(cfg.aperture, domain_theta_max)
        global_summary["domain_floor_hits"] = domain_floor_hits
        global_summary["domain_floor_total"] = domain_floor_total
        global_summary["domain_floor_hit_frac"] = (
            domain_floor_hits / domain_floor_total if domain_floor_total > 0 else 0.0
        )

    summary = {
        "n_batches": len(batches),
        "entities": entity_summary,
        "pairs": pair_summary,
        "global": global_summary,
    }

    _log_summary(summary)
    return summary, raw


def _log_summary(summary: dict) -> None:
    g = summary["global"]
    logger.info(
        f"[diagnostics] curv={g['curv']:.4f} L_CLIP={g['L_CLIP']:.4f} "
        f"L_pos={g['L_pos']:.4f} L_neg={g['L_neg']}"
    )
    if "K_eff" in g:
        logger.info(
            f"[diagnostics] theta_max={g['theta_max']:.4f} K_eff={g['K_eff']:.4f} "
            f"domain_floor_hits={g['domain_floor_hits']}/{g['domain_floor_total']} "
            f"({g['domain_floor_hit_frac']:.4%})"
        )
    for name, s in summary["entities"].items():
        logger.info(
            f"[diagnostics][{name}] rho: mean={s['rho_mean']:.4f} "
            f"p5={s['rho_p5']:.4f} p50={s['rho_p50']:.4f} p95={s['rho_p95']:.4f} | "
            f"aperture(deg): mean={s['aperture_deg_mean']:.2f} "
            f"p5={s['aperture_deg_p5']:.2f} p50={s['aperture_deg_p50']:.2f} "
            f"p95={s['aperture_deg_p95']:.2f} spread={s['aper_spread_deg']:.2f} | "
            f"saturation_frac={s['saturation_frac']:.4f}"
        )
    for name, s in summary["pairs"].items():
        neg_str = f"{s['active_hinge_frac_neg']:.4f}" if s["active_hinge_frac_neg"] is not None else "disabled"
        logger.info(
            f"[diagnostics][{name}] active_hinge: pos={s['active_hinge_frac_pos']:.4f} "
            f"neg={neg_str} | satisfaction: true={s['satisfaction_rate_true']:.4f} "
            f"random={s['satisfaction_rate_random']:.4f} | "
            f"radial_ordering_acc={s['radial_ordering_accuracy']:.4f} "
            f"median_radial_gap={s['median_radial_gap']:.4f}"
        )
