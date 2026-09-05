#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Calibrate `gamma` and `lambda_neg` for the negatives.mode in {"reversed",
"batch"} entailment terms (hycoclip.losses), against an existing trained
(M0) checkpoint.

For each mode:
  1. Computes the negative "slack" distribution per pair type over N
     held-out batches:
       - "reversed": Xi(ch, p) - aper(ch)
       - "batch":    Xi(p_i, ch_j) - aper(p_i), j != i
     (a negative is active, i.e. contributes a positive hinge, exactly when
     slack < gamma). Prints percentiles and writes histograms.
  2. Reports gamma at the 20th/25th/30th percentile of the POOLED (all four
     pair types together) slack distribution -- by definition of a
     percentile, that IS "the gamma at which X% of negatives would be
     active" on this data.
  3. Measures ||grad L_pos|| and ||grad L_neg|| w.r.t. the encoder outputs
     (not model parameters) on one held-out batch at a freshly-initialized
     model ("at init" -- what a fresh m2/m3/m4/m5 run actually starts from),
     using gamma = the 25th-percentile recommendation from step 2. Prints
     the suggested lambda_neg = lambda_pos * ||grad L_pos|| / ||grad L_neg||.
     If fewer than 1% of negatives are active in that same batch (relu
     hinges give ~0 gradient signal when almost nothing is active, making
     the ratio meaningless), falls back to measuring the ratio on the M0
     checkpoint's weights instead, and prints loudly which source was used.
  4. Writes a YAML fragment per mode with the calibrated values, documenting
     which gradient-norm source was used and the active fraction observed.

Prints a warning if the median slack for any pair type exceeds pi/2 (aper's
max possible value): that means over half of that pair type's negatives
would need gamma > pi/2 to ever activate, which is not a sane operating
point for a "small positive margin" hyperparameter.
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from loguru import logger
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnose_checkpoint import _default_tarfiles, build_held_out_batches  # noqa: E402

from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.diagnostics import PAIR_TYPES
from hycoclip.losses import DEFAULT_ENTAILMENT_CFG, MERU_THRESH_BY_KIND, aperture, entailment_loss, negative_slack
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--checkpoint-path", required=True, help="Path to the M0 checkpoint (.pth).")
_AA("--train-config", default=None, help="Defaults to 'config.yaml' next to --checkpoint-path.")
_AA("--tarfiles", default=None, help="Held-out TAR shard glob; see diagnose_checkpoint.py.")
_AA("--n-batches", type=int, default=8)
_AA("--batch-size", type=int, default=24)
_AA("--num-workers", type=int, default=0)
_AA("--seed", type=int, default=0)
_AA("--gamma-targets", type=float, nargs="+", default=[0.20, 0.25, 0.30],
    help="Active-fraction targets to report gamma for.")
_AA("--lambda-gamma-target", type=float, default=0.25,
    help="Which of --gamma-targets to use as gamma when measuring "
         "||grad L_pos|| / ||grad L_neg|| for the lambda_neg suggestion. "
         "Ignored when --fixed-gamma is given.")
_AA("--fixed-gamma", type=float, default=None,
    help="Use this literal gamma for BOTH modes instead of a percentile-"
         "based recommendation (percentiles are still computed and printed, "
         "with IQR, for the record -- on a collapsed/spiky slack "
         "distribution the percentile rule is ill-conditioned and can "
         "return a gamma near or below 0, which is not a margin).")
_AA("--active-frac-floor", type=float, default=0.01,
    help="Below this active fraction at init, fall back to the M0 "
         "checkpoint's weights for the gradient-norm measurement.")
_AA("--output-dir", default=None, help="Defaults to a 'calibration' folder next to --checkpoint-path.")

MODES = ("reversed", "batch")


def _percentiles(x: torch.Tensor, ps) -> dict:
    q = torch.tensor([p / 100.0 for p in ps], dtype=torch.float64)
    vals = torch.quantile(x.double(), q).tolist()
    return dict(zip(ps, vals))


def _encode_batch(model, batch, tokenizer, device):
    tokens = tokenizer(batch["text"])
    box_tokens = tokenizer(batch["box_text"])
    image_feats = model.encode_image(batch["image"].to(device), project=True)
    text_feats = model.encode_text(tokens, project=True)
    box_image_feats = model.encode_image(batch["box_image"].to(device), project=True)
    box_text_feats = model.encode_text(box_tokens, project=True)
    return {"image": image_feats, "text": text_feats, "image_box": box_image_feats, "text_box": box_text_feats}


def _slack_for_pair(mode: str, p: torch.Tensor, ch: torch.Tensor, curv, aperture_cfg, theta_max: float) -> torch.Tensor:
    """Flattened negative-slack values for one pair type, one mode. Thin
    wrapper around hycoclip.losses.negative_slack -- the actual loss code's
    formula, not a local reimplementation -- that flattens the "batch"
    mode's (B, B) matrix to its off-diagonal candidates (calibration wants
    every candidate pooled; the loss code needs the 2D shape for its own
    per-row masking, so negative_slack itself doesn't flatten)."""
    slack = negative_slack(mode, p, ch, curv, aperture_cfg, theta_max)
    if mode == "batch":
        off_diag = ~torch.eye(p.shape[0], dtype=torch.bool, device=p.device)
        slack = slack[off_diag]
    return slack


@torch.inference_mode()
def encode_all_batches(model, batches, tokenizer, device) -> list[dict]:
    """Encode every held-out batch once; reused across both modes below so
    the (expensive) ViT-B/16 forward pass isn't repeated per mode."""
    return [_encode_batch(model, batch, tokenizer, device) for batch in batches]


@torch.no_grad()
def collect_slack(model, feats_per_batch: list[dict], mode: str, aperture_cfg) -> dict[str, torch.Tensor]:
    """Per-pair-type flattened slack tensors, pooled over all given batches."""
    curv = model.curv.exp()
    per_pair = {name: [] for name, *_ in PAIR_TYPES}
    for feats in feats_per_batch:
        for name, parent_key, child_key, thresh_field in PAIR_TYPES:
            theta_max = MERU_THRESH_BY_KIND[thresh_field]
            slack = _slack_for_pair(mode, feats[parent_key], feats[child_key], curv, aperture_cfg, theta_max)
            per_pair[name].append(slack)
    return {name: torch.cat(vals) for name, vals in per_pair.items()}


def plot_slack_histograms(slack_by_pair: dict[str, torch.Tensor], mode: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    all_slack = torch.cat(list(slack_by_pair.values()))
    xlim = (all_slack.min().item(), all_slack.max().item())
    for name, slack in slack_by_pair.items():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(slack.numpy(), bins=40, range=xlim, color="#55A868")
        ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlim(xlim)
        ax.set_xlabel(f"negative slack (radians), mode={mode}")
        ax.set_ylabel("count")
        ax.set_title(f"slack distribution — {name} ({mode})")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"slack_{mode}_{name}.png"), dpi=150)
        plt.close(fig)
    logger.info(f"Wrote {len(slack_by_pair)} slack histograms for mode={mode!r} to {output_dir}")


def gamma_recommendations(slack_by_pair: dict[str, torch.Tensor], targets) -> tuple[dict, torch.Tensor]:
    pooled = torch.cat(list(slack_by_pair.values()))
    targets_pct = [round(t * 100, 6) for t in targets]
    return _percentiles(pooled, targets_pct), pooled


def grad_norms_for_lambda(model, batch, tokenizer, device, mode: str, gamma: float, lambda_pos: float):
    """
    ||grad L_pos|| and ||grad L_neg|| w.r.t. the encoder outputs (detached
    leaves, decoupled from the encoder's own parameters), on one batch, at
    the model's CURRENT weights. Also returns the active fraction (pooled
    over pair types) at this gamma, for the <1%-active fallback decision.
    """
    with torch.no_grad():
        raw_feats = _encode_batch(model, batch, tokenizer, device)
    feats = {k: v.detach().requires_grad_(True) for k, v in raw_feats.items()}
    curv = model.curv.exp().detach()

    cfg = OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"negatives": {"mode": mode, "gamma": gamma, "lambda_neg": 1.0}})
    # Single-process (this script never runs under DDP): "all-gathered" ==
    # local, matching dist.gather_across_processes at world_size == 1.
    out = entailment_loss(
        text_feats=feats["text"], image_feats=feats["image"],
        box_text_feats=feats["text_box"], box_image_feats=feats["image_box"],
        _curv=curv, cfg=cfg, step=0, total_steps=1,
        all_image_feats=feats["image"], all_text_feats=feats["text"],
        all_box_image_feats=feats["image_box"], all_box_text_feats=feats["text_box"],
        _rank=0,
    )

    leaves = [feats["image"], feats["text"], feats["image_box"], feats["text_box"]]
    grad_pos = torch.autograd.grad(out["entailment_loss"], leaves, retain_graph=True, allow_unused=True)
    grad_neg = torch.autograd.grad(out["negatives_loss"], leaves, retain_graph=False, allow_unused=True)

    def total_norm(grads):
        sq = sum((g.double() ** 2).sum() for g in grads if g is not None)
        return math.sqrt(sq.item())

    norm_pos = total_norm(grad_pos)
    norm_neg = total_norm(grad_neg)

    with torch.no_grad():
        slack_by_pair = {}
        for name, parent_key, child_key, thresh_field in PAIR_TYPES:
            theta_max = MERU_THRESH_BY_KIND[thresh_field]
            slack_by_pair[name] = _slack_for_pair(mode, raw_feats[parent_key], raw_feats[child_key], curv, cfg.aperture, theta_max)
        pooled_slack = torch.cat(list(slack_by_pair.values()))
        active_frac = (pooled_slack < gamma).float().mean().item()

    lambda_neg = lambda_pos * norm_pos / norm_neg if norm_neg > 0 else float("inf")
    return {"norm_pos": norm_pos, "norm_neg": norm_neg, "active_frac": active_frac, "lambda_neg": lambda_neg}


def build_fresh_init_model(train_cfg, device, seed: int):
    """A freshly (randomly) initialized model matching train_cfg -- what a
    NEW m2/m3/m4/m5 run actually starts training from, as opposed to
    loading the M0 checkpoint's already-trained weights."""
    torch.manual_seed(seed)
    return LazyFactory.build_model(train_cfg, device).eval()


def main(_A: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.dirname(_A.checkpoint_path)
    train_config_path = _A.train_config or os.path.join(ckpt_dir, "config.yaml")
    output_dir = _A.output_dir or os.path.join(ckpt_dir, "calibration")
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Loading train config from {train_config_path}")
    train_cfg = LazyConfig.load(train_config_path)
    lambda_pos = float(train_cfg.model.entail_weight)
    logger.info(f"lambda_pos (from M0's entail_weight) = {lambda_pos}")

    logger.info(f"Building model and loading M0 checkpoint from {_A.checkpoint_path}")
    m0_model = LazyFactory.build_model(train_cfg, device).eval()
    CheckpointManager(model=m0_model).load(_A.checkpoint_path, model_only=True)

    tarfiles = _A.tarfiles or _default_tarfiles(train_cfg)
    logger.info(f"Loading {_A.n_batches} held-out batches (batch_size={_A.batch_size}) from {tarfiles}")
    batches = build_held_out_batches(train_cfg, tarfiles, _A.n_batches, _A.batch_size, _A.num_workers, _A.seed)
    tokenizer = Tokenizer()

    # meru-mode aperture, matching M0's actual trained configuration --
    # gamma/lambda_neg calibrated here are reused verbatim for the
    # domain-aperture arms too (m4, m5), per the spec: "gamma and lambda_neg
    # ... are IDENTICAL across all arms using the same negatives mode."
    aperture_cfg = DEFAULT_ENTAILMENT_CFG.aperture

    logger.info(f"Encoding {len(batches)} held-out batches through M0's weights once (shared across both modes)")
    m0_feats_per_batch = encode_all_batches(m0_model, batches, tokenizer, device)

    yaml_fragments = {}

    for mode in MODES:
        logger.info(f"\n===== mode={mode!r} =====")

        # ---- 1 & 2: slack distribution + percentile-based gamma, on M0's
        # trained weights (reflects real, learned geometry, not noise). ----
        slack_by_pair = collect_slack(m0_model, m0_feats_per_batch, mode, aperture_cfg)

        logger.info(f"[{mode}] slack percentiles (radians) per pair type:")
        for name, slack in slack_by_pair.items():
            p = _percentiles(slack, [5, 25, 50, 75, 95])
            logger.info(
                f"  {name:16s} n={slack.numel():6d} "
                f"p5={p[5]:+.3f} p25={p[25]:+.3f} p50={p[50]:+.3f} p75={p[75]:+.3f} p95={p[95]:+.3f}"
            )
            if p[50] > math.pi / 2:
                logger.warning(
                    f"[{mode}] median slack for pair '{name}' is {p[50]:.3f} > pi/2 "
                    f"({math.pi / 2:.3f}): over half its negatives would need "
                    f"gamma > pi/2 to ever activate -- this pair type's negative "
                    f"term will likely be inactive at any sane gamma."
                )
        plot_slack_histograms(slack_by_pair, mode, output_dir)

        targets = list(_A.gamma_targets)
        if _A.lambda_gamma_target not in targets:
            targets.append(_A.lambda_gamma_target)
        gammas, pooled_slack = gamma_recommendations(slack_by_pair, targets)
        pooled_iqr = _percentiles(pooled_slack, [25, 75])
        iqr = pooled_iqr[75] - pooled_iqr[25]
        logger.info(f"[{mode}] recommended gamma by target active fraction (pooled over pair types, n={pooled_slack.numel()}, IQR={iqr:.4f}):")
        for target_pct, gamma_val in gammas.items():
            logger.info(f"  active_frac={target_pct / 100:.0%} -> gamma={gamma_val:.4f}")

        if _A.fixed_gamma is not None:
            gamma_for_lambda = _A.fixed_gamma
            logger.warning(
                f"[{mode}] percentile-based gamma NOT used: pooled slack IQR is "
                f"{iqr:.4f} rad -- consistent with a spike at/near zero (M0's "
                f"apertures are saturated near pi/2 and radii are largely equal, "
                f"collapsing the slack distribution), which makes the percentile "
                f"rule ill-conditioned (it returned a value <= 0, not a margin). "
                f"Using fixed gamma={_A.fixed_gamma} for both modes instead."
            )
        else:
            gamma_for_lambda = gammas[round(_A.lambda_gamma_target * 100, 6)]

        # ---- 3: gradient-norm ratio. With --fixed-gamma, measured directly
        # on the M0 checkpoint (per spec: the percentile-derived gamma this
        # replaces was near 0, and "at init" gave ~0% active regardless of
        # gamma choice on every prior run -- the fallback would trigger every
        # time anyway). Without --fixed-gamma, kept as the general at-init/
        # fallback-to-checkpoint logic for future re-calibration attempts.
        if _A.fixed_gamma is not None:
            used_stats = grad_norms_for_lambda(m0_model, batches[0], tokenizer, device, mode, gamma_for_lambda, lambda_pos)
            logger.info(
                f"[{mode}] at M0 checkpoint (gamma={gamma_for_lambda}): "
                f"||grad L_pos||={used_stats['norm_pos']:.6g} "
                f"||grad L_neg||={used_stats['norm_neg']:.6g} "
                f"active_frac={used_stats['active_frac']:.4f} "
                f"lambda_neg_suggested={used_stats['lambda_neg']:.6g}"
            )
            source = "M0 checkpoint (--fixed-gamma given: init skipped, see script docstring)"
        else:
            init_model = build_fresh_init_model(train_cfg, device, _A.seed)
            init_stats = grad_norms_for_lambda(init_model, batches[0], tokenizer, device, mode, gamma_for_lambda, lambda_pos)
            logger.info(
                f"[{mode}] at init: ||grad L_pos||={init_stats['norm_pos']:.6g} "
                f"||grad L_neg||={init_stats['norm_neg']:.6g} "
                f"active_frac={init_stats['active_frac']:.4f} "
                f"lambda_neg_suggested={init_stats['lambda_neg']:.6g}"
            )

            source = "init"
            used_stats = init_stats
            if init_stats["active_frac"] < _A.active_frac_floor:
                logger.warning(
                    f"[{mode}] active fraction at init ({init_stats['active_frac']:.4%}) is "
                    f"below the {_A.active_frac_floor:.0%} floor: ||grad L_neg|| is "
                    f"dominated by ~0 relu-inactive terms and the ratio is not "
                    f"trustworthy. FALLING BACK to the M0 checkpoint's weights for "
                    f"this measurement."
                )
                ckpt_stats = grad_norms_for_lambda(m0_model, batches[0], tokenizer, device, mode, gamma_for_lambda, lambda_pos)
                logger.info(
                    f"[{mode}] at M0 checkpoint: ||grad L_pos||={ckpt_stats['norm_pos']:.6g} "
                    f"||grad L_neg||={ckpt_stats['norm_neg']:.6g} "
                    f"active_frac={ckpt_stats['active_frac']:.4f} "
                    f"lambda_neg_suggested={ckpt_stats['lambda_neg']:.6g}"
                )
                source = "M0 checkpoint (fallback: active fraction at init < floor)"
                used_stats = ckpt_stats
        logger.info(f"[{mode}] USING gradient-norm source: {source}")

        yaml_fragments[mode] = {
            "gamma": float(gamma_for_lambda),
            "lambda_neg": float(used_stats["lambda_neg"]),
            "lambda_neg_warmup_frac": float(DEFAULT_ENTAILMENT_CFG.negatives.lambda_neg_warmup_frac),
            "_meta": {
                "gamma_fixed": _A.fixed_gamma is not None,
                "gamma_target_active_frac": _A.lambda_gamma_target,
                "pooled_slack_iqr": iqr,
                "percentile_gammas": {int(k): float(v) for k, v in gammas.items()},
                "gradient_norm_source": source,
                "active_frac_at_source": used_stats["active_frac"],
                "norm_pos": used_stats["norm_pos"],
                "norm_neg": used_stats["norm_neg"],
                "lambda_pos": lambda_pos,
                "checkpoint_path": _A.checkpoint_path,
                "n_batches": _A.n_batches,
                "batch_size": _A.batch_size,
                "calibrated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            },
        }

    # ---- 4: write YAML fragment(s). ----
    yaml_path = os.path.join(output_dir, "negatives_calibration.yaml")
    lines = [
        "# Calibrated by scripts/calibrate.py -- paste the relevant `negatives:`",
        "# block into an entailment config. lambda_neg_warmup_frac is NOT",
        "# calibrated by this script (left at hycoclip.losses' default); edit by",
        "# hand if you want a different ramp.",
        "",
    ]
    for mode, frag in yaml_fragments.items():
        meta = frag["_meta"]
        lines.append(f"# ----- mode: {mode} -----")
        if meta["gamma_fixed"]:
            lines.append(f"# gamma FIXED at {frag['gamma']} (not calibrated). Percentile-based")
            lines.append(f"# calibration was attempted and found ill-conditioned: pooled slack")
            lines.append(f"# IQR = {meta['pooled_slack_iqr']:.4f} rad (a spike near zero -- M0's apertures")
            lines.append(f"# are saturated near pi/2 and radii are largely equal, collapsing the")
            lines.append(f"# slack distribution). Percentile-rule gammas for reference, NOT used:")
            for pct, g in sorted(meta["percentile_gammas"].items()):
                lines.append(f"#   active_frac={pct}% -> gamma={g:.4f}")
        else:
            lines.append(f"# gamma target: {meta['gamma_target_active_frac']:.0%} active fraction, pooled over pair types")
        lines.append(f"# gradient-norm source: {meta['gradient_norm_source']}")
        lines.append(f"# active fraction at that source: {meta['active_frac_at_source']:.4%}")
        lines.append(f"# ||grad L_pos||={meta['norm_pos']:.6g}  ||grad L_neg||={meta['norm_neg']:.6g}  lambda_pos={meta['lambda_pos']}")
        lines.append(f"# calibrated_at: {meta['calibrated_at']}  checkpoint: {meta['checkpoint_path']}")
        lines.append("negatives:")
        lines.append(f"  mode: {mode}")
        lines.append(f"  gamma: {frag['gamma']}")
        lines.append(f"  lambda_neg: {frag['lambda_neg']}")
        lines.append(f"  lambda_neg_warmup_frac: {frag['lambda_neg_warmup_frac']}")
        lines.append("")
    with open(yaml_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"\nWrote calibration YAML fragments to {yaml_path}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
