#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Pre-training smoke test: run N steps of one arm config from a fresh
(untrained) init, at a reduced batch size, checkpointing nothing, purely to
exercise the training machinery before committing to a real 90k-iteration
run. Reports, per step and as a final summary:

  - NaN/Inf in the loss or in any parameter's gradient (checked every step)
  - domain floor-hit count over the whole run (should be 0 for a healthy
    domain arm on real data -- see hycoclip.losses.read_and_reset_domain_floor_stats)
  - theta_max / lambda_neg (schedule values, evaluated against the arm's
    OWN configured total_steps=90000, not this smoke run's step count, so
    the reported movement is what the real run would actually see this
    early, not an artificially accelerated preview)
  - realized negative-active fraction at steps 1/50/100/200 (recomputed via
    hycoclip.losses.negative_slack on the same batch, since hycoclip_loss's
    own logging dict has the loss values but not the raw active fraction)
  - L_CLIP / L_pos / L_neg as three separate numbers, every step
  - wall-clock time per step
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from loguru import logger
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.diagnostics import PAIR_TYPES
from hycoclip.losses import (
    MERU_THRESH_BY_KIND, negative_slack, read_and_reset_domain_floor_stats,
    theta_max_at, lambda_neg_at,
)
from hycoclip.tokenizer import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--arm", required=True, choices=["m0", "m1", "m2", "m3", "m4", "m5"])
_AA("--config-dir", default="configs/arms")
_AA("--n-steps", type=int, default=200)
_AA("--batch-size", type=int, default=8, help="Reduced per-step batch size (this is a smoke test, not a real run).")
_AA("--num-workers", type=int, default=0)
_AA("--seed", type=int, default=0)
_AA("--box-seed", type=int, default=None,
    help="Overrides dataset.mapper.seed (the box-index draw only) "
         "independently of --seed (which also seeds the webdataset shuffle "
         "buffer and torch.manual_seed for model init). Defaults to --seed "
         "if not given. Lets two runs share every other seed while only the "
         "box draw differs, or vice versa.")
_AA("--report-steps", type=int, nargs="+", default=[1, 50, 100, 200])
_AA("--output-json", default=None)
_AA("--resume-from", default=None,
    help="Load model/optimizer/accumulated-history state saved by a previous "
         "chunk (--save-to) and continue from its saved step + 1. Needed "
         "because a single process here cannot run 200 real steps within "
         "this sandbox's ~600 CPU-second-per-process ulimit -- see the "
         "session notes; a full 200-step run is split into chunks.")
_AA("--save-to", default=None,
    help="Save model/optimizer/accumulated-history state here at the end "
         "of this invocation, for the next chunk's --resume-from. The "
         "final chunk (that reaches --n-steps) also writes --output-json.")


def build_smoke_dataloader(cfg, batch_size, num_workers, seed, box_seed):
    """The arm's OWN dataset config (real GRIT tar shards, real
    train-time RandomResizedCrop augmentation), just with a reduced
    batch_size and a small shuffle buffer so this starts up fast.

    box_seed overrides dataset.mapper.seed directly, breaking its normal
    "${...train.seed}" interpolation -- this is what lets two runs hold the
    box-index draw fixed (or deliberately vary it) independently of the
    shuffle-buffer seed."""
    from hydra.utils import instantiate
    dataset_cfg = OmegaConf.merge(cfg.dataset, {"buffer_size": 64, "seed": seed})
    dataset_cfg.mapper.seed = box_seed
    dataset = instantiate(dataset_cfg)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        collate_fn=LazyFactory.safe_collate,
    )


@torch.no_grad()
def realized_active_fraction(model, batch, tokenizer, device, cfg, step, total_steps):
    """Recompute, on the same batch, the pooled (over all 4 pair types)
    fraction of negatives with slack < gamma -- hycoclip_loss's own logging
    dict has L_neg's value but not this raw fraction. Single-process (this
    smoke test never runs under DDP): "batch" mode negatives are computed
    against this batch's own local features, matching world_size=1's
    all-gathered == local convention used throughout this codebase's tests."""
    if cfg.negatives.mode == "none":
        return None
    tokens = tokenizer(batch["text"])
    box_tokens = tokenizer(batch["box_text"])
    feats = {
        "image": model.encode_image(batch["image"].to(device), project=True),
        "text": model.encode_text(tokens, project=True),
        "image_box": model.encode_image(batch["box_image"].to(device), project=True),
        "text_box": model.encode_text(box_tokens, project=True),
    }
    curv = model.curv.exp()
    domain_theta_max = theta_max_at(step, total_steps, cfg.aperture) if cfg.aperture.mode == "domain" else None

    all_slack = []
    for name, parent_key, child_key, thresh_field in PAIR_TYPES:
        theta_max = domain_theta_max if cfg.aperture.mode == "domain" else MERU_THRESH_BY_KIND[thresh_field]
        slack = negative_slack(cfg.negatives.mode, feats[parent_key], feats[child_key], curv, cfg.aperture, theta_max)
        if cfg.negatives.mode == "batch":
            off_diag = ~torch.eye(feats[parent_key].shape[0], dtype=torch.bool, device=device)
            slack = slack[off_diag]
        all_slack.append(slack.flatten())
    pooled = torch.cat(all_slack)
    return (pooled < cfg.negatives.gamma).float().mean().item()


def main(_A: argparse.Namespace):
    device = torch.device("cpu")
    total_steps = 90000  # matches the real m0-m5 runs' configured num_iterations

    config_path = os.path.join(_A.config_dir, f"{_A.arm}.py")
    logger.info(f"[{_A.arm}] Loading {config_path}")
    cfg = LazyConfig.load(config_path)
    ecfg = cfg.model.entailment_cfg
    logger.info(f"[{_A.arm}] aperture.mode={ecfg.aperture.mode!r} negatives.mode={ecfg.negatives.mode!r}")

    torch.manual_seed(_A.seed)
    model = LazyFactory.build_model(cfg, device)
    model.train()
    optimizer = LazyFactory.build_optimizer(cfg, model)
    tokenizer = Tokenizer()

    box_seed = _A.box_seed if _A.box_seed is not None else _A.seed
    logger.info(f"[{_A.arm}] seed={_A.seed} box_seed={box_seed}")
    loader = build_smoke_dataloader(cfg, _A.batch_size, _A.num_workers, _A.seed, box_seed)
    loader_iter = iter(loader)

    read_and_reset_domain_floor_stats()  # clear any leftover state

    nan_inf_steps = []
    step_times = []
    logging_history_first = None
    logging_history_last = None
    active_frac_report = {}
    theta_max_report = {}
    lambda_neg_report = {}
    step_time_report = {}
    domain_floor_hits_acc = 0
    domain_floor_total_acc = 0
    L_CLIP_sum, L_CLIP_count = 0.0, 0
    L_pos_sum, L_pos_count = 0.0, 0
    start_step = 1

    # A single process here cannot run 200 real forward+backward steps
    # within this sandbox's ~600 CPU-second-per-process ulimit (measured:
    # ~8.3 CPU-sec/step even at the most efficient thread count, i.e.
    # ~1660 CPU-seconds for 200 steps -- not a threading problem, a hard
    # ceiling). --resume-from/--save-to split a full run into chunks, each
    # its own process/ulimit budget, continuing the SAME model/optimizer/
    # step-counter/accumulated-history. The held-out data stream itself is
    # NOT continued across chunks (a fresh DataLoader restarts the
    # webdataset shuffle from the same seed each invocation) -- irrelevant
    # to what this smoke test checks (model/optimizer/schedule behaviour,
    # not genuine data coverage).
    if _A.resume_from is not None:
        state = torch.load(_A.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["last_step"] + 1
        nan_inf_steps = state["nan_inf_steps"]
        step_times = state["step_times"]
        logging_history_first = state["logging_history_first"]
        logging_history_last = state["logging_history_last"]
        active_frac_report = state["active_frac_report"]
        theta_max_report = state["theta_max_report"]
        lambda_neg_report = state["lambda_neg_report"]
        step_time_report = state["step_time_report"]
        domain_floor_hits_acc = state["domain_floor_hits_acc"]
        domain_floor_total_acc = state["domain_floor_total_acc"]
        L_CLIP_sum = state.get("L_CLIP_sum", 0.0)
        L_CLIP_count = state.get("L_CLIP_count", 0)
        L_pos_sum = state.get("L_pos_sum", 0.0)
        L_pos_count = state.get("L_pos_count", 0)
        logger.info(f"[{_A.arm}] Resumed from {_A.resume_from}: continuing at step {start_step}")

    report_steps = set(_A.report_steps)
    end_step = start_step + _A.n_steps - 1

    for step in range(start_step, end_step + 1):
        batch = next(loader_iter)
        t0 = time.perf_counter()

        tokens = tokenizer(batch["text"])
        box_tokens = tokenizer(batch["box_text"])
        optimizer.zero_grad()
        output_dict = model(
            batch["image"].to(device), batch["box_image"].to(device),
            tokens, box_tokens, step=step, total_steps=total_steps,
        )
        loss = output_dict["loss"]
        loss.backward()

        loss_finite = torch.isfinite(loss).item()
        grad_finite = all(
            torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
        )
        if not (loss_finite and grad_finite):
            nan_inf_steps.append(step)
            logger.error(f"[{_A.arm}] step {step}: loss_finite={loss_finite} grad_finite={grad_finite}")

        optimizer.step()
        step_times.append(time.perf_counter() - t0)

        current_logging = {
            k: (v.item() if torch.is_tensor(v) else v)
            for k, v in output_dict["logging"].items() if k != "batch_effective_B"
        }
        if logging_history_first is None:
            logging_history_first = current_logging
        logging_history_last = current_logging

        if current_logging.get("contrastive_loss") is not None:
            L_CLIP_sum += current_logging["contrastive_loss"]
            L_CLIP_count += 1
        if current_logging.get("entailment_loss") is not None:
            L_pos_sum += current_logging["entailment_loss"]
            L_pos_count += 1

        if step in report_steps:
            step_time_report[step] = step_times[-1]
            theta_max_report[step] = theta_max_at(step, total_steps, ecfg.aperture)
            lambda_neg_report[step] = lambda_neg_at(step, total_steps, ecfg.negatives)
            model.eval()
            active_frac_report[step] = realized_active_fraction(model, batch, tokenizer, device, ecfg, step, total_steps)
            model.train()
            logger.info(
                f"[{_A.arm}] step {step:4d}: L_CLIP={current_logging.get('contrastive_loss'):.4f} "
                f"L_pos={current_logging.get('entailment_loss'):.4f} "
                f"L_neg={current_logging.get('negatives_loss', 'n/a')} "
                f"theta_max={theta_max_report[step]:.4f} lambda_neg={lambda_neg_report[step]:.4f} "
                f"active_frac={active_frac_report[step]} "
                f"step_time={step_times[-1]*1000:.1f}ms"
            )

    chunk_floor_hits, chunk_floor_total = read_and_reset_domain_floor_stats()
    floor_hits = domain_floor_hits_acc + chunk_floor_hits
    floor_total = domain_floor_total_acc + chunk_floor_total

    if _A.save_to is not None:
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "last_step": end_step,
            "nan_inf_steps": nan_inf_steps,
            "step_times": step_times,
            "logging_history_first": logging_history_first,
            "logging_history_last": logging_history_last,
            "active_frac_report": active_frac_report,
            "theta_max_report": theta_max_report,
            "lambda_neg_report": lambda_neg_report,
            "step_time_report": step_time_report,
            "domain_floor_hits_acc": floor_hits,
            "domain_floor_total_acc": floor_total,
            "L_CLIP_sum": L_CLIP_sum, "L_CLIP_count": L_CLIP_count,
            "L_pos_sum": L_pos_sum, "L_pos_count": L_pos_count,
        }, _A.save_to)
        logger.info(f"[{_A.arm}] Saved chunk state (through step {end_step}) to {_A.save_to}")

    summary = {
        "arm": _A.arm,
        "aperture_mode": ecfg.aperture.mode,
        "negatives_mode": ecfg.negatives.mode,
        "last_step_completed": end_step,
        "batch_size": _A.batch_size,
        "nan_inf_steps": nan_inf_steps,
        "domain_floor_hits": floor_hits,
        "domain_floor_total": floor_total,
        "theta_max_at_steps": theta_max_report,
        "lambda_neg_at_steps": lambda_neg_report,
        "active_frac_at_steps": active_frac_report,
        "mean_step_time_s_this_chunk": sum(step_times) / len(step_times) if step_times else None,
        "step_time_at_report_steps_s": step_time_report,
        "L_CLIP_step1": logging_history_first.get("contrastive_loss"),
        "L_pos_step1": logging_history_first.get("entailment_loss"),
        "L_neg_step1": logging_history_first.get("negatives_loss"),
        "L_CLIP_final": logging_history_last.get("contrastive_loss"),
        "L_pos_final": logging_history_last.get("entailment_loss"),
        "L_neg_final": logging_history_last.get("negatives_loss"),
        "L_CLIP_mean": L_CLIP_sum / L_CLIP_count if L_CLIP_count else None,
        "L_pos_mean": L_pos_sum / L_pos_count if L_pos_count else None,
        "seed": _A.seed,
        "box_seed": box_seed,
    }

    logger.info(f"[{_A.arm}] SUMMARY: {json.dumps(summary, indent=2, default=str)}")

    output_json = _A.output_json or f"/tmp/smoke_{_A.arm}.json"
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"[{_A.arm}] Wrote {output_json}")


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
