#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Calibrate ``negatives.gamma`` and ``negatives.lambda_neg`` for arm **m6**
(aperture=domain @ theta_max_final=60deg, K_eff=0.173; negatives=batch), on
a *trained* checkpoint -- by default the M1@20k checkpoint
(output/training/m1/checkpoint_00020000.pth).

Why a separate script from ``scripts/calibrate.py``:

  * ``calibrate.py`` hard-codes the MERU aperture
    (``aperture_cfg = DEFAULT_ENTAILMENT_CFG.aperture``) and, in "batch"
    mode, feeds ``MERU_THRESH_BY_KIND`` (0.7 / 1.2) in as ``theta_max`` --
    which is a *multiplier* in meru mode but the cone-angle *cap itself*
    (radians) in domain mode. m6 is a domain arm with a single annealed cap
    (``theta_max_at`` -> ``theta_max_final`` post-warmup), identical for
    every pair type. This script uses that.
  * m6's gamma is taken straight from the batch-mode negative-slack
    histogram at the 20-30% active point (the spec's method), *not* the
    ``--fixed-gamma 0.1`` fallback the m0-m5 provenance in
    ``configs/arms/_frozen.py`` had to use -- that fallback existed only
    because M0's MERU apertures were saturated near pi/2 and collapsed the
    slack distribution. m6's realized ceiling is ~57.5deg, so the slack
    distribution is not collapsed and the percentile rule is well-posed.
  * lambda_neg carries an extra multiplicative ``--false-neg-factor``
    (default 0.5), per the spec: "the same for lambda by gradient-norm
    matching, with the 0.5 factor for B's false-negative risk."
  * the gradient-norm ratio is measured on the *checkpoint's* weights, not
    at fresh init (the spec: "Calibrate ... on a trained checkpoint, not
    fresh init. You already found fresh init gives exact zeros.").

Everything geometric (Xi, aperture, the batch slack ``Xi(p_i, ch_j) -
aper(p_i)``, the relu hinge) goes through ``hycoclip.losses`` /
``hycoclip.lorentz`` unchanged -- no formula is re-implemented here.

NOTE (softplus): the spec's m6 block also sets ``softplus_tau: 0.05`` and
asks for a re-run of the "section 1" softplus-vs-relu equivalence check.
``hycoclip/losses.py`` currently has **no** softplus hinge -- every hinge
is ``torch.clamp(..., min=0)`` (relu). This script therefore calibrates
gamma/lambda against the relu hinge that is actually in the code. The
active-hinge *set* (``slack < gamma``) is identical under relu and a
softplus with tau this small; the gradient-norm ratio would move modestly
under softplus (softer shoulder => larger, smoother ``||grad L_neg||``).
Calibrate.py-style provenance is written to the output so a later softplus
re-run can be compared against it.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from loguru import logger
from omegaconf import OmegaConf

from hycoclip import lorentz as L  # noqa: E402,F401  (kept for parity / interactive use)
from hycoclip.config import LazyConfig, LazyFactory  # noqa: E402
from hycoclip.diagnostics import PAIR_TYPES, RAD2DEG  # noqa: E402
from hycoclip.losses import (  # noqa: E402
    DEFAULT_ENTAILMENT_CFG,
    aperture,
    entailment_loss,
    k_eff,
    negative_slack,
    theta_max_at,
)
from hycoclip.tokenizer import Tokenizer  # noqa: E402
from hycoclip.utils.checkpointing import CheckpointManager  # noqa: E402

import glob
from hycoclip.data.webdataset_mapper import GroundedDatasetTarMapper, ImageTextWebDataset


def _default_tarfiles(train_cfg) -> str:
    example_glob = train_cfg.dataset.tarfiles[0]
    tar_dir = os.path.dirname(example_glob)
    shards = sorted(glob.glob(os.path.join(tar_dir, "*.tar")))
    if not shards:
        raise FileNotFoundError(f"No TAR shards found under {tar_dir!r}.")
    logger.warning(
        f"No --tarfiles given and HyCoCLIP has no official held-out split; "
        f"defaulting to the highest-indexed shard: {shards[-1]}"
    )
    return shards[-1]


def build_held_out_batches(train_cfg, tarfiles: str, n_batches: int, batch_size: int,
                            num_workers: int, seed: int) -> list[dict]:
    # Eval-style preprocessing (deterministic resize + center-crop), NOT the
    # training-time random-resized-crop augmentation -- appropriate for a
    # diagnostics snapshot.
    dataset = ImageTextWebDataset(
        tarfiles=tarfiles,
        mapper=GroundedDatasetTarMapper(),  # default image_transform: Resize+CenterCrop+ToTensor
        buffer_size=64,
        initial_buffer_size=16,
        seed=seed,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        collate_fn=LazyFactory.safe_collate,
    )
    loader_iter = iter(loader)
    batches = [next(loader_iter) for _ in range(n_batches)]
    return batches


_DEFAULT_CKPT = "/leonardo_scratch/fast/IscrC_TBSP/anja/output/training/m1/checkpoint_00020000.pth"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--checkpoint-path", default=_DEFAULT_CKPT, help="Trained checkpoint (.pth). Default: M1@20k.")
_AA("--train-config", default=None, help="Defaults to 'config.yaml' next to --checkpoint-path.")
_AA("--tarfiles", default=None, help="Held-out TAR shard glob; see diagnose_checkpoint.py.")
_AA("--n-batches", type=int, default=24)
_AA("--batch-size", type=int, default=16)
_AA("--num-workers", type=int, default=2)
_AA("--seed", type=int, default=0)
# --- m6 aperture (domain, K_eff=0.173) ---
_AA("--rho-min", type=float, default=0.4)
_AA("--theta-max-final", type=float, default=1.0472, help="60 deg. K_eff = 0.5*rho_min*sin(theta_max_final).")
_AA("--theta-max-warmup-frac", type=float, default=0.15)
_AA("--anneal-eval", choices=["final", "midwarm"], default="final",
    help="Which point of the theta_max anneal to calibrate at. 'final' "
         "(default) = the post-warmup steady-state cone (theta_max_final); "
         "'midwarm' = halfway through warmup, a wider cone / looser check.")
# --- gamma from the slack histogram ---
_AA("--gamma-targets", type=float, nargs="+", default=[0.20, 0.25, 0.30],
    help="Pooled-slack active-fraction targets to report gamma for.")
_AA("--lambda-gamma-target", type=float, default=0.25,
    help="Which --gamma-targets entry to use as gamma for the lambda_neg "
         "gradient-norm measurement.")
# --- lambda_neg ---
_AA("--lambda-pos", type=float, default=None,
    help="L_pos weight. Default: model.entail_weight from the train config.")
_AA("--false-neg-factor", type=float, default=0.5,
    help="Extra multiplier on lambda_neg for batch mode's false-negative "
         "risk (spec: 0.5).")
# --- guardrail ---
_AA("--guardrail-floor", type=float, default=0.005,
    help="If a pair type's active-hinge fraction at the chosen gamma is "
         "below this after warmup, that pair type's negative term is "
         "effectively negatives=none -- flagged, and 'degenerate_negatives' "
         "is recommended for the run manifest.")
_AA("--override-curv", type=float, default=None,
    help="Overwrite the checkpoint's learned curvature with this FIXED value "
         "before encoding (configs/fixed/c*.py set model.learn_curv=False, so "
         "the arm trains at a pinned c). Rescales rho = sqrt(c)*||x_space|| and "
         "enforce_domain's shift, so both aper and Xi move. The encoder weights "
         "are still whatever the checkpoint learned at ITS curvature -- this is "
         "an extrapolation, not a substitute for a checkpoint trained at c.")
_AA("--disable-pair", action="append", default=None,
    help="Pair type(s) whose negative term is switched off (gamma=None). "
         "Repeatable. Defaults to ['cross_image']; pass 'none' to calibrate all four.")
# --- negative-term variant (must match the arm being calibrated) ---
_AA("--hard-k", type=int, default=None,
    help="negatives.hard_k of the arm: mean over the k hardest negatives per "
         "anchor at the TRAINING batch size. When set, the grad-norm match "
         "mirrors training (each batch's anchors vs. the candidates pooled over "
         "ALL held-out batches) with k scaled to the same hardest fraction.")
_AA("--detach-aperture", action="store_true",
    help="negatives.detach_aperture of the arm (omega detached in L_neg only).")
_AA("--label", default=None, help="Tag for the output filenames, e.g. 'c6'.")
_AA("--output-dir", default=None, help="Defaults to a 'calibration_m6' folder next to --checkpoint-path.")

MODE = "batch"


def _percentiles(x: torch.Tensor, ps) -> dict:
    # q must live on x's device: torch.quantile refuses a cross-device pair, and
    # every earlier calibration ran on CPU so this only shows up on GPU.
    x = x.double()
    q = torch.tensor([p / 100.0 for p in ps], dtype=torch.float64, device=x.device)
    return dict(zip(ps, torch.quantile(x, q).tolist()))


def _encode_batch(model, batch, tokenizer, device) -> dict:
    tokens = tokenizer(batch["text"])
    box_tokens = tokenizer(batch["box_text"])
    image_feats = model.encode_image(batch["image"].to(device), project=True)
    text_feats = model.encode_text(tokens, project=True)
    box_image_feats = model.encode_image(batch["box_image"].to(device), project=True)
    box_text_feats = model.encode_text(box_tokens, project=True)
    return {"image": image_feats, "text": text_feats, "image_box": box_image_feats, "text_box": box_text_feats}


@torch.inference_mode()
def encode_all_batches(model, batches, tokenizer, device) -> list[dict]:
    return [_encode_batch(model, b, tokenizer, device) for b in batches]


@torch.no_grad()
def collect_slack_and_angles(feats_per_batch, curv, aperture_cfg, theta_max):
    """Per-pair-type flattened, pooled:
      * ``slack``        -- batch-mode negative slack Xi(p_i, ch_j) - aper(p_i)
                            over off-diagonal j (what gamma_B is calibrated on)
      * ``xi_offdiag``   -- the raw off-diagonal angles Xi(p_i, ch_j)
      * ``xi_diag``      -- the TRUE-pair angles Xi(p_i, ch_i): the spec's
                            "Xi ~= 37 / 32 / 53 / 93 deg" containment numbers
      * ``ap_parent``    -- aper(p_i)
    """
    slack = {name: [] for name, *_ in PAIR_TYPES}
    xi_offdiag = {name: [] for name, *_ in PAIR_TYPES}
    xi_diag = {name: [] for name, *_ in PAIR_TYPES}
    ap_parent = {name: [] for name, *_ in PAIR_TYPES}
    for feats in feats_per_batch:
        for name, parent_key, child_key, _thresh in PAIR_TYPES:
            p, ch = feats[parent_key], feats[child_key]
            B = p.shape[0]
            off = ~torch.eye(B, dtype=torch.bool, device=p.device)
            s = negative_slack(MODE, p, ch, curv, aperture_cfg, theta_max)  # (B, B)
            slack[name].append(s[off])
            Xi = L.pairwise_oxy_angle(p, ch, curv)
            xi_offdiag[name].append(Xi[off])
            xi_diag[name].append(torch.diagonal(Xi))
            ap_parent[name].append(aperture(p, curv, aperture_cfg, theta_max))
    cat = lambda d: {k: torch.cat(v) for k, v in d.items()}
    return cat(slack), cat(xi_offdiag), cat(xi_diag), cat(ap_parent)


def plot_hist(slack_by_pair, pooled, per_pair_gamma, targets, tkey, output_dir):
    """One histogram per pair type; each pair's own 20/25/30th-percentile
    gammas drawn as vertical lines (the chosen target is solid, the others
    dashed). Disabled pairs (not in per_pair_gamma) get no gamma line."""
    os.makedirs(output_dir, exist_ok=True)
    lo = min(pooled.min().item(), 0.0)
    hi = pooled.max().item()
    for name, s in {**slack_by_pair, "POOLED": pooled}.items():
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.hist(s.cpu().numpy(), bins=50, range=(lo, hi), color="#4C72B0")
        ax.axvline(0.0, color="black", lw=0.8, ls="--")
        for t in targets:
            g = per_pair_gamma.get(name, {}).get(t)
            if g is None:
                continue
            ax.axvline(g, color="#C44E52", lw=1.4 if t == tkey else 0.9,
                       ls="-" if t == tkey else ":")
            ax.text(g, ax.get_ylim()[1] * 0.92, f"{int(t*100)}%", rotation=90,
                    va="top", ha="right", fontsize=7, color="#C44E52")
        disabled = name not in per_pair_gamma and name != "POOLED"
        ax.set_xlabel("batch negative slack  Xi(p_i, ch_j) - aper(p_i)  (radians)")
        ax.set_ylabel("count")
        ax.set_title(f"m6 slack -- {name}" + ("  [term DISABLED]" if disabled else "  (active when slack < gamma)"))
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"slack_m6_{name}.png"), dpi=150)
        plt.close(fig)
    logger.info(f"Wrote {len(slack_by_pair) + 1} slack histograms to {output_dir}")


def grad_norm_ratio(model, batches, tokenizer, device, aperture_cfg, gamma_spec, lambda_pos,
                    neg_extra=None, pool_batches=None):
    """||grad L_pos|| and ||grad L_neg|| w.r.t. the (detached) encoder
    outputs, at the checkpoint's CURRENT weights, averaged over
    `batches` (each measured independently, norms then averaged -- reduces
    the single-batch noise the original calibrate.py had). Single process
    => all-gathered == local (world_size 1).

    `gamma_spec` is the per-pair mapping {pair: float | None} -- passed
    straight through as `negatives.gamma` so ||grad L_neg|| is measured with
    exactly the per-pair gammas m6 will train under (cross_image's None term
    off, the other three live).

    `neg_extra` is merged into `negatives` (e.g. hard_k / detach_aperture).
    With `pool_batches`, each of `batches` is an anchor set scored against
    the candidates of ALL `pool_batches` concatenated (it must start with
    `batches`, in order) -- the training-time local-anchor / all-gathered-
    candidate layout, with `_rank` = the batch index."""
    cfg = OmegaConf.merge(
        DEFAULT_ENTAILMENT_CFG,
        {"aperture": aperture_cfg,
         "negatives": {"mode": MODE, "lambda_neg": 1.0,
                       "batch_mask_sim_threshold": None, "batch_subsample_m": None}},
    )
    OmegaConf.set_struct(cfg, False)
    cfg.negatives.gamma = dict(gamma_spec)  # scalar node -> per-pair mapping (None allowed)
    for k, v in (neg_extra or {}).items():
        cfg.negatives[k] = v
    OmegaConf.set_struct(cfg, True)

    def tn(gs):
        return math.sqrt(sum((g.double() ** 2).sum().item() for g in gs if g is not None))

    curv = model.curv.exp().detach()
    pooled = None
    if pool_batches is not None:
        with torch.no_grad():
            enc = [_encode_batch(model, b, tokenizer, device) for b in pool_batches]
        pooled = {k: torch.cat([e[k] for e in enc]) for k in enc[0]}

    per_batch = []
    for b_idx, batch in enumerate(batches):
        if pooled is None:
            with torch.no_grad():
                raw = _encode_batch(model, batch, tokenizer, device)
            feats = {k: v.detach().requires_grad_(True) for k, v in raw.items()}
            local, rank = feats, 0
        else:
            feats = {k: v.detach().clone().requires_grad_(True) for k, v in pooled.items()}
            B = len(batch["text"])
            local = {k: v[b_idx * B:(b_idx + 1) * B] for k, v in feats.items()}
            rank = b_idx
        out = entailment_loss(
            text_feats=local["text"], image_feats=local["image"],
            box_text_feats=local["text_box"], box_image_feats=local["image_box"],
            _curv=curv, cfg=cfg, step=1, total_steps=1,  # step>=warm => theta_max_final
            all_image_feats=feats["image"], all_text_feats=feats["text"],
            all_box_image_feats=feats["image_box"], all_box_text_feats=feats["text_box"],
            _rank=rank,
        )
        leaves = [feats["image"], feats["text"], feats["image_box"], feats["text_box"]]
        g_pos = torch.autograd.grad(out["entailment_loss"], leaves, retain_graph=True, allow_unused=True)
        g_neg = torch.autograd.grad(out["negatives_loss"], leaves, retain_graph=False, allow_unused=True)
        per_batch.append((tn(g_pos), tn(g_neg)))

    ps = sorted(p for p, _ in per_batch)
    ns = sorted(n for _, n in per_batch)
    _median = lambda xs: xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
    norm_pos_mean = sum(ps) / len(ps)
    norm_neg_mean = sum(ns) / len(ns)
    norm_pos_med, norm_neg_med = _median(ps), _median(ns)
    # L_pos grad norm is heavy-tailed on this checkpoint (a few batches carry
    # near-singular oxy_angle Jacobians) -- median ratio is the headline,
    # mean ratio reported alongside.
    ratio_med = norm_pos_med / norm_neg_med if norm_neg_med > 0 else float("inf")
    ratio_mean = norm_pos_mean / norm_neg_mean if norm_neg_mean > 0 else float("inf")
    return {"norm_pos": norm_pos_med, "norm_neg": norm_neg_med, "ratio": ratio_med,
            "norm_pos_mean": norm_pos_mean, "norm_neg_mean": norm_neg_mean, "ratio_mean": ratio_mean,
            "n_grad_batches": len(per_batch),
            "candidate_pool_B": None if pooled is None else pooled["text"].shape[0],
            "neg_extra": dict(neg_extra or {}),
            "per_batch_norms": per_batch,
            "theta_max_used": theta_max_at(1, 1, cfg.aperture)}


def main(_A):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.dirname(_A.checkpoint_path)
    train_config_path = _A.train_config or os.path.join(ckpt_dir, "config.yaml")
    output_dir = _A.output_dir or os.path.join(
        ckpt_dir, "calibration_m6" + (f"_{_A.label}" if _A.label else ""))
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"train config: {train_config_path}")
    train_cfg = LazyConfig.load(train_config_path)
    lambda_pos = float(_A.lambda_pos if _A.lambda_pos is not None else train_cfg.model.entail_weight)
    logger.info(f"lambda_pos = {lambda_pos}  (checkpoint: {_A.checkpoint_path})")

    model = LazyFactory.build_model(train_cfg, device).eval()
    CheckpointManager(model=model).load(_A.checkpoint_path, model_only=True)
    curv_ckpt = model.curv.exp().item()
    if _A.override_curv is not None:
        with torch.no_grad():
            model.curv.fill_(math.log(_A.override_curv))
        logger.warning(
            f"curv OVERRIDDEN: checkpoint learned {curv_ckpt:.5f} -> pinned {_A.override_curv} "
            f"(configs/fixed/c*.py train with learn_curv=False). Encoder weights are still "
            f"the checkpoint's; treat the result as an extrapolation."
        )
    curv = model.curv.exp().detach()
    logger.info(f"curv (exp) = {curv.item():.5f}  (checkpoint's own: {curv_ckpt:.5f})")

    # --- m6 aperture cfg + operating-point theta_max ---
    aperture_cfg = OmegaConf.create({
        "mode": "domain",
        "rho_min": float(_A.rho_min),
        "theta_max_final": float(_A.theta_max_final),
        "theta_max_warmup_frac": float(_A.theta_max_warmup_frac),
    })
    if _A.anneal_eval == "final":
        theta_max = theta_max_at(1, 1, aperture_cfg)              # == theta_max_final
    else:
        theta_max = theta_max_at(1, 20, aperture_cfg)             # ~ halfway through a 15% warmup
    K_eff = k_eff(aperture_cfg, _A.theta_max_final)
    realized_ceiling_deg = math.degrees(math.asin(math.sin(theta_max)))  # at rho == rho_min
    logger.info(f"m6 aperture: rho_min={_A.rho_min}  theta_max_final={_A.theta_max_final:.4f} "
                f"({math.degrees(_A.theta_max_final):.1f} deg)  K_eff={K_eff:.4f}")
    logger.info(f"calibrating at theta_max={theta_max:.4f} ({math.degrees(theta_max):.2f} deg), "
                f"anneal_eval={_A.anneal_eval}")

    tarfiles = _A.tarfiles or _default_tarfiles(train_cfg)
    logger.info(f"loading {_A.n_batches} x {_A.batch_size} held-out samples from {tarfiles}")
    batches = build_held_out_batches(train_cfg, tarfiles, _A.n_batches, _A.batch_size, _A.num_workers, _A.seed)
    tokenizer = Tokenizer()

    feats_per_batch = encode_all_batches(model, batches, tokenizer, device)
    slack_by_pair, xi_by_pair, xi_diag_by_pair, ap_by_pair = collect_slack_and_angles(
        feats_per_batch, curv, aperture_cfg, theta_max)
    pooled = torch.cat(list(slack_by_pair.values()))

    # ---- 0: TRUE-pair containment cross-check (spec's Xi ~= 37/32/53/93 deg) ----
    logger.info(f"true-pair containment at m6 cone (theta_max={math.degrees(theta_max):.1f} deg):")
    for name, xd in xi_diag_by_pair.items():
        apd = ap_by_pair[name]  # aper(p_i), aligned per-sample with the diagonal
        contain = (xd <= apd).float().mean().item()
        logger.info(
            f"  {name:15s} Xi_diag mean={xd.mean().item() * RAD2DEG:6.2f}deg "
            f"(p50={_percentiles(xd, [50])[50] * RAD2DEG:6.2f})  "
            f"aper mean={apd.mean().item() * RAD2DEG:6.2f}deg  contained={contain:6.1%}"
        )

    # ---- 1-2: off-diagonal slack distribution + percentile gamma ----
    logger.info("per-pair-type batch negative slack (off-diagonal, radians):")
    pair_report = {}
    for name, s in slack_by_pair.items():
        p = _percentiles(s, [5, 25, 50, 75, 95])
        xi_mean = xi_by_pair[name].mean().item()
        xi_diag_mean = xi_diag_by_pair[name].mean().item()
        ap_mean = ap_by_pair[name].mean().item()
        pair_report[name] = {
            "n_offdiag_pairs": int(s.numel()),
            "Xi_offdiag_mean_rad": xi_mean, "Xi_offdiag_mean_deg": xi_mean * RAD2DEG,
            "Xi_truepair_mean_rad": xi_diag_mean, "Xi_truepair_mean_deg": xi_diag_mean * RAD2DEG,
            "aper_parent_mean_rad": ap_mean, "aper_parent_mean_deg": ap_mean * RAD2DEG,
            "truepair_contained_frac": (xi_diag_by_pair[name] <= ap_by_pair[name]).float().mean().item(),
            "slack_p5": p[5], "slack_p25": p[25], "slack_p50": p[50], "slack_p75": p[75], "slack_p95": p[95],
        }
        logger.info(
            f"  {name:15s} n={s.numel():7d}  Xi_offdiag_mean={xi_mean * RAD2DEG:6.2f}deg  "
            f"aper_mean={ap_mean * RAD2DEG:6.2f}deg  "
            f"slack p5/p50/p95 = {p[5]:+.3f}/{p[50]:+.3f}/{p[95]:+.3f} rad"
        )

    # cross_image's negative term is disabled structurally (not calibrated):
    # its Xi ~= 91-93 deg is never containable -- arcsin caps aper at 90 deg,
    # and box_image ~= full_image in GRIT (median radial gap ~ 8e-4). A live
    # term there is dead weight, so gamma[cross_image] = None.
    if _A.disable_pair is None:
        DISABLED = ("cross_image",)
    elif [d.lower() for d in _A.disable_pair] == ["none"]:
        DISABLED = ()
    else:
        DISABLED = tuple(_A.disable_pair)
    valid = {name for name, *_ in PAIR_TYPES}
    assert set(DISABLED) <= valid, f"--disable-pair got {set(DISABLED) - valid}, expected subset of {valid}"
    live = [name for name, *_ in PAIR_TYPES if name not in DISABLED]

    # ---- PER-PAIR gamma: 20/25/30th percentile of THAT pair's own slack ----
    targets = sorted(set(list(_A.gamma_targets) + [_A.lambda_gamma_target]))
    tkey = _A.lambda_gamma_target
    per_pair_gamma = {}   # {pair: {target: gamma}}
    for name in live:
        per_pair_gamma[name] = _percentiles(slack_by_pair[name], [round(t * 100, 6) for t in targets])
        per_pair_gamma[name] = {t: per_pair_gamma[name][round(t * 100, 6)] for t in targets}
    logger.info("per-pair gamma = percentile of that pair's OWN off-diagonal slack:")
    for name in live:
        row = "  ".join(f"{int(t*100)}%->{per_pair_gamma[name][t]:+.4f}" for t in targets)
        s = slack_by_pair[name]
        iqr = _percentiles(s, [25, 75]); iqr = iqr[75] - iqr[25]
        logger.info(f"  {name:15s} {row}   (slack IQR={iqr:.3f} rad, n={s.numel()})")
    logger.info(f"  {'cross_image':15s} DISABLED (gamma=null) -- structurally inactive, not calibrated")

    gamma_spec = {name: per_pair_gamma[name][tkey] for name in live}
    gamma_spec["cross_image"] = None
    logger.info(f"gamma_spec (target {tkey:.0%}): " +
                "  ".join(f"{k}={'null' if v is None else format(v, '+.4f')}" for k, v in gamma_spec.items()))

    # active-hinge fraction each live pair sees at its OWN gamma (~= target by
    # construction) + at the other two targets, for the record.
    active_frac = {}
    for t in targets:
        active_frac[t] = {}
        for name in live:
            g = per_pair_gamma[name][t]
            active_frac[t][name] = (slack_by_pair[name] < g).float().mean().item()
        active_frac[t]["cross_image"] = 0.0  # disabled
    logger.info(f"active-hinge fraction at the chosen per-pair gammas (target {tkey:.0%}):")
    for name in live:
        logger.info(f"  {name:15s} {active_frac[tkey][name]:7.2%}")
    logger.info(f"  {'cross_image':15s}   n/a  (term disabled)")

    # ---- gradient-norm ratio ON THE CHECKPOINT, with the per-pair gammas ----
    neg_extra, pool_batches, hard_k_cal = {}, None, None
    if _A.detach_aperture:
        neg_extra["detach_aperture"] = True
    if _A.hard_k is not None:
        # Same hardest FRACTION of the candidate pool as in training:
        # k/(B_train-1) == k_cal/(B_pool-1).
        B_train = int(train_cfg.train.total_batch_size)
        B_pool = _A.n_batches * _A.batch_size
        hard_k_cal = max(1, round(_A.hard_k * (B_pool - 1) / (B_train - 1)))
        neg_extra["hard_k"] = hard_k_cal
        pool_batches = batches
        logger.info(f"hard_k={_A.hard_k} at B_train={B_train} -> hard_k={hard_k_cal} over the "
                    f"pooled B={B_pool} candidates for the grad-norm match")
    gn = grad_norm_ratio(model, batches[:min(8, len(batches))], tokenizer, device, aperture_cfg, gamma_spec,
                         lambda_pos, neg_extra=neg_extra, pool_batches=pool_batches)
    lambda_neg_raw = lambda_pos * gn["ratio"]                       # gradient-norm-matched
    lambda_neg = _A.false_neg_factor * lambda_neg_raw               # x 0.5 for B's false-negative risk
    logger.info(
        f"grad-norm match on CHECKPOINT weights, {gn['n_grad_batches']} batches "
        f"(3 live pair terms, cross_image off):"
    )
    logger.info(f"  MEDIAN  ||grad L_pos||={gn['norm_pos']:.5g}  ||grad L_neg||={gn['norm_neg']:.5g}  ratio={gn['ratio']:.5g}")
    logger.info(f"  mean    ||grad L_pos||={gn['norm_pos_mean']:.5g}  ||grad L_neg||={gn['norm_neg_mean']:.5g}  ratio={gn['ratio_mean']:.5g}")
    logger.info(f"  (L_pos grad norm is heavy-tailed on this ckpt -- per-batch: "
                f"{[round(p, 2) for p, _ in gn['per_batch_norms']]})")
    logger.info(f"lambda_neg (median-matched)              = lambda_pos * ratio_med    = {lambda_neg_raw:.5g}")
    logger.info(f"lambda_neg (x {_A.false_neg_factor} false-neg factor)          = {lambda_neg:.5g}   <-- USE THIS")
    logger.info(f"lambda_neg (mean-matched, x {_A.false_neg_factor}, for comparison) = {_A.false_neg_factor * lambda_pos * gn['ratio_mean']:.5g}")

    # ---- guardrail: a live pair whose slack is so collapsed that its 25th
    # percentile gamma barely separates active from inactive (IQR ~ 0), or
    # that still ends up < floor active at its own gamma. ----
    degenerate = [name for name in live if active_frac[tkey][name] < _A.guardrail_floor]
    collapsed = []
    for name in live:
        q = _percentiles(slack_by_pair[name], [25, 75])
        if (q[75] - q[25]) < 0.02:  # < ~1.1 deg spread across the middle half
            collapsed.append(name)
    manifest_flag = bool(degenerate) or bool(collapsed)
    if degenerate:
        logger.warning(f"GUARDRAIL: live pair(s) {degenerate} still < {_A.guardrail_floor:.1%} active "
                       f"at their own per-pair gamma -- something is off.")
    if collapsed:
        logger.warning(f"GUARDRAIL: live pair(s) {collapsed} have a near-degenerate slack distribution "
                       f"(middle-half spread < 0.02 rad) -- the percentile gamma is ill-conditioned there.")
    logger.warning("GUARDRAIL: cross_image negative term is DISABLED by design. Write "
                   "'degenerate_negatives' (cross_image) into the m6 run manifest and log "
                   "active-hinge fraction per pair type every 100 steps during training.")
    if not manifest_flag:
        logger.info(f"GUARDRAIL: the 3 live pair terms are all >= {_A.guardrail_floor:.1%} active with a "
                    f"well-conditioned slack distribution at their per-pair gamma.")

    # ---- write outputs ----
    result = {
        "arm": "m6",
        "checkpoint_path": _A.checkpoint_path,
        "train_config_path": train_config_path,
        "calibrated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "n_batches": _A.n_batches, "batch_size": _A.batch_size, "seed": _A.seed,
        "tarfiles": tarfiles,
        "curv_exp": curv.item(),
        "curv_checkpoint_own": curv_ckpt,
        "curv_overridden": _A.override_curv is not None,
        "label": _A.label,
        "aperture": OmegaConf.to_container(aperture_cfg, resolve=True),
        "K_eff": K_eff,
        "theta_max_calibrated_at_rad": theta_max,
        "theta_max_calibrated_at_deg": math.degrees(theta_max),
        "anneal_eval": _A.anneal_eval,
        "realized_ceiling_deg_at_rho_min": realized_ceiling_deg,
        "lambda_pos": lambda_pos,
        "false_neg_factor": _A.false_neg_factor,
        "gamma_targets": targets,
        "gamma_chosen_target": tkey,
        "disabled_pairs": list(DISABLED),
        "per_pair_gamma_by_target": {name: {str(t): g for t, g in per_pair_gamma[name].items()} for name in live},
        "gamma_spec": gamma_spec,   # {pair: float | None} -- this is negatives.gamma for m6
        "grad_norm": gn,
        "lambda_neg_gradnorm_matched": lambda_neg_raw,
        "lambda_neg": lambda_neg,
        "hard_k": _A.hard_k,
        "hard_k_calibrated_with": hard_k_cal,
        "detach_aperture": bool(_A.detach_aperture),
        "active_frac_by_target": {str(t): active_frac[t] for t in targets},
        "per_pair": pair_report,
        "guardrail_floor": _A.guardrail_floor,
        "guardrail_degenerate_live_pairs": degenerate,
        "guardrail_collapsed_live_pairs": collapsed,
        "manifest_degenerate_negatives": ["cross_image"] + degenerate + collapsed,
        "softplus_note": (
            "hycoclip/losses.py has no softplus hinge (all torch.clamp(min=0)). "
            "gamma/lambda_neg above are calibrated against the relu hinge in the code. "
            "softplus_tau=0.05 from the m6 spec is NOT yet implemented; re-run this "
            "script after it is, to compare."
        ),
    }
    json_path = os.path.join(output_dir, "calibration_m6.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"wrote {json_path}")

    plot_hist(slack_by_pair, pooled, per_pair_gamma, targets, tkey, output_dir)

    def _g(name):
        return "None" if gamma_spec[name] is None else f"{gamma_spec[name]:.4f}"
    _pp = "  ".join(
        f"{name}: 20/25/30% -> {per_pair_gamma[name][0.20]:.4f}/{per_pair_gamma[name][0.25]:.4f}/{per_pair_gamma[name][0.30]:.4f}"
        for name in live
    )
    # paste-ready config fragment
    frag = f"""\
# ---- m6 calibrated negatives block (paste into configs/arms/_frozen.py) ----
# scripts/calibrate_m6.py --checkpoint-path {_A.checkpoint_path}
#   --n-batches {_A.n_batches} --batch-size {_A.batch_size} --num-workers 0
#   --theta-max-final {_A.theta_max_final} --anneal-eval {_A.anneal_eval}
#   (OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 -- login-node ulimit: 600s CPU / 1GB RSS)
# checkpoint: {_A.checkpoint_path}  (curv={curv.item():.4f})
# aperture: domain, rho_min={_A.rho_min}, theta_max_final={_A.theta_max_final} ({math.degrees(_A.theta_max_final):.1f} deg), K_eff={K_eff:.4f}
# calibrated at theta_max={math.degrees(theta_max):.2f} deg; realized ceiling at rho_min = {realized_ceiling_deg:.2f} deg
# gamma: per-pair, = the {tkey:.0%} percentile of THAT pair's own off-diagonal slack.
#   {_pp}
#   cross_image: None (term disabled -- structurally uncontainable)
# lambda_neg: {_A.false_neg_factor} * lambda_pos({lambda_pos}) * MEDIAN ||grad L_pos||/||grad L_neg|| = {_A.false_neg_factor} * {lambda_pos} * {gn['ratio']:.3f} = {lambda_neg:.4f}
#   median grad norms over {gn['n_grad_batches']} ckpt batches, per-pair gammas applied (cross_image off):
#   negatives variant: hard_k={_A.hard_k} (k={hard_k_cal} over pooled B={gn['candidate_pool_B']}), detach_aperture={bool(_A.detach_aperture)}
#   L_pos={gn['norm_pos']:.3f}  L_neg={gn['norm_neg']:.3f}   (mean ratio {gn['ratio_mean']:.3f} -> lambda_neg {_A.false_neg_factor * lambda_pos * gn['ratio_mean']:.3f}; L_pos grad heavy-tailed)
# guardrail: cross_image DISABLED by design; live degenerate={degenerate or 'none'}; collapsed={collapsed or 'none'}
NEG_BATCH_M6 = dict(
    mode="batch",
    gamma=dict(
        text_image={_g('text_image')},
        box_text_image={_g('box_text_image')},
        cross_text={_g('cross_text')},
        cross_image=None,   # disabled: Xi ~= 91-93 deg, never containable
    ),
    lambda_neg={lambda_neg:.4f},
    lambda_neg_warmup_frac=0.10,
    batch_mask_sim_threshold=None,
    batch_subsample_m=None,
)
APERTURE_DOMAIN_60 = dict(
    mode="domain",
    rho_min={_A.rho_min},
    theta_max_final={_A.theta_max_final},
    theta_max_warmup_frac={_A.theta_max_warmup_frac},
)
"""
    frag_path = os.path.join(output_dir, "m6_fragment.py")
    with open(frag_path, "w") as f:
        f.write(frag)
    logger.info(f"wrote {frag_path}")
    print("\n" + frag)


if __name__ == "__main__":
    main(parser.parse_args())
