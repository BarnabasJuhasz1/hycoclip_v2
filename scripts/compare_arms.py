#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Read the m0-m5 entailment-ablation arms' logged metrics and emit a markdown
comparison table, plus a 2x3 (aperture x negatives) main-effects breakdown.

Expects, per arm output directory:
  - diagnostics/diagnostics.json   (scripts/diagnose_checkpoint.py's output:
        radial ordering accuracy, positive-vs-random satisfaction rates,
        aperture spread per entity type, final curvature, saturation
        fraction)
  - eval_zero_shot_classification.json  (scripts/evaluate.py --output-json,
        with configs/eval_zero_shot_classification.py: per-dataset accuracy)
  - eval_zero_shot_retrieval.json       (scripts/evaluate.py --output-json,
        with configs/eval_zero_shot_retrieval.py: per-dataset/direction R@k)

Any file that does not exist yet is reported as "N/A" in the table rather
than raising -- most of m1-m5 have not been trained yet at the time this
script is being written, so a mostly-empty table is the expected output
until those runs exist. Arm m0 defaults to the existing M0 checkpoint's own
directory (its diagnostics.json already exists; run scripts/evaluate.py
against it separately for the zero-shot numbers).

Usage:
    python scripts/compare_arms.py \\
        --arm m0=/path/to/hycoclip_vanila \\
        --arm m1=/path/to/m1/output \\
        ... \\
        --output comparison.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from loguru import logger

from hycoclip.diagnostics import ENTITY_TYPES, PAIR_TYPES

ARMS = ("m0", "m1", "m2", "m3", "m4", "m5")

# The 2x3 factorial design this whole ablation is: aperture in {meru, domain}
# x negatives in {none, reversed, batch}. Fixed by the configs, not read
# from anywhere -- if scripts/assert_configs_comparable.py passes, this
# mapping is guaranteed accurate.
APERTURE_OF = {"m0": "meru", "m1": "domain", "m2": "meru", "m3": "meru", "m4": "domain", "m5": "domain"}
NEGATIVES_OF = {"m0": "none", "m1": "none", "m2": "reversed", "m3": "batch", "m4": "reversed", "m5": "batch"}

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--arm", action="append", default=[], metavar="NAME=DIR",
    help="Output directory for one arm, e.g. --arm m0=/path/to/run. Repeat "
         "for each arm; arms not given are reported as entirely N/A.")
_AA("--output", default="arm_comparison.md")


def parse_arm_dirs(arm_args: list[str]) -> dict[str, str]:
    out = {}
    for a in arm_args:
        if "=" not in a:
            raise ValueError(f"--arm must be NAME=DIR, got {a!r}")
        name, path = a.split("=", 1)
        if name not in ARMS:
            raise ValueError(f"Unknown arm {name!r}, expected one of {ARMS}")
        out[name] = path
    return out


def _load_json(path: str) -> dict | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_diagnostics(arm_dir: str | None) -> dict | None:
    if arm_dir is None:
        return None
    path = os.path.join(arm_dir, "diagnostics", "diagnostics.json")
    return _load_json(path)


def load_eval(arm_dir: str | None, name: str) -> dict | None:
    if arm_dir is None:
        return None
    return _load_json(os.path.join(arm_dir, name))


def _mean(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def classification_acc(eval_cls: dict | None) -> float | None:
    """Mean accuracy across every dataset key (plain dataset names, 0-100)."""
    if eval_cls is None:
        return None
    return _mean(list(eval_cls.values()))


def retrieval_recall(eval_retr: dict | None, k: int) -> float | None:
    """Mean recall@k across every dataset/direction key ('*_r{k}')."""
    if eval_retr is None:
        return None
    vals = [v for key, v in eval_retr.items() if key.endswith(f"_r{k}")]
    return _mean(vals)


def diag_metrics(diag: dict | None) -> dict:
    """Extract the requested per-arm scalars from a diagnostics.json."""
    if diag is None:
        return {
            "curv": None, "radial_ordering_acc": None,
            "satisfaction_true": None, "satisfaction_random": None,
            "saturation_frac": None,
            **{f"aper_spread_{e}": None for e in ENTITY_TYPES},
        }
    g, entities, pairs = diag["global"], diag["entities"], diag["pairs"]
    return {
        "curv": g.get("curv"),
        "radial_ordering_acc": _mean([p["radial_ordering_accuracy"] for p in pairs.values()]),
        "satisfaction_true": _mean([p["satisfaction_rate_true"] for p in pairs.values()]),
        "satisfaction_random": _mean([p["satisfaction_rate_random"] for p in pairs.values()]),
        "saturation_frac": _mean([e["saturation_frac"] for e in entities.values()]),
        **{f"aper_spread_{name}": entities[name]["aper_spread_deg"] for name in ENTITY_TYPES},
    }


def collect_all_metrics(arm_dirs: dict[str, str]) -> dict[str, dict]:
    metrics = {}
    for arm in ARMS:
        arm_dir = arm_dirs.get(arm)
        diag = load_diagnostics(arm_dir)
        eval_cls = load_eval(arm_dir, "eval_zero_shot_classification.json")
        eval_retr = load_eval(arm_dir, "eval_zero_shot_retrieval.json")

        m = {
            "dir": arm_dir,
            "zero_shot_acc": classification_acc(eval_cls),
            "retrieval_r1": retrieval_recall(eval_retr, 1),
            "retrieval_r5": retrieval_recall(eval_retr, 5),
            **diag_metrics(diag),
        }
        metrics[arm] = m
    return metrics


def _fmt(v, suffix="") -> str:
    if v is None:
        return "N/A"
    return f"{v:.3f}{suffix}"


COLUMNS = [
    ("zero_shot_acc", "zero-shot acc (%)", "%"),
    ("retrieval_r1", "retrieval R@1 (%)", "%"),
    ("retrieval_r5", "retrieval R@5 (%)", "%"),
    ("radial_ordering_acc", "radial ordering acc", ""),
    ("satisfaction_true", "satisfaction (true)", ""),
    ("satisfaction_random", "satisfaction (random)", ""),
    ("saturation_frac", "saturation frac", ""),
    ("curv", "final curv", ""),
] + [(f"aper_spread_{e}", f"aper spread {e} (deg)", "") for e in ENTITY_TYPES]


def render_main_table(metrics: dict[str, dict]) -> str:
    header = "| arm | aperture | negatives | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|" + "---|" * (3 + len(COLUMNS))
    rows = [header, sep]
    for arm in ARMS:
        m = metrics[arm]
        cells = [_fmt(m[key], suffix) for key, _, suffix in COLUMNS]
        rows.append(f"| {arm} | {APERTURE_OF[arm]} | {NEGATIVES_OF[arm]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_main_effects(metrics: dict[str, dict], metric_key: str, metric_label: str) -> str:
    """
    2x3 grid: rows = aperture level, cols = negatives level, cell = that
    arm's value (this design has exactly one arm per cell, no replication).
    Row/column margins are the actual main effects: the average value for
    that factor level, holding it fixed while averaging over the other
    factor.
    """
    aperture_levels = ["meru", "domain"]
    negatives_levels = ["none", "reversed", "batch"]
    arm_by_cell = {(APERTURE_OF[a], NEGATIVES_OF[a]): a for a in ARMS}

    header = f"| {metric_label} | " + " | ".join(negatives_levels) + " | **row mean (aperture main effect)** |"
    sep = "|" + "---|" * (2 + len(negatives_levels))
    rows = [header, sep]
    for ap in aperture_levels:
        row_vals = []
        cells = []
        for neg in negatives_levels:
            arm = arm_by_cell[(ap, neg)]
            v = metrics[arm][metric_key]
            row_vals.append(v)
            cells.append(f"{_fmt(v)} ({arm})")
        row_mean = _mean(row_vals)
        rows.append(f"| **{ap}** | " + " | ".join(cells) + f" | **{_fmt(row_mean)}** |")

    col_means = []
    for neg in negatives_levels:
        vals = [metrics[arm_by_cell[(ap, neg)]][metric_key] for ap in aperture_levels]
        col_means.append(_mean(vals))
    rows.append(
        "| **col mean (negatives main effect)** | "
        + " | ".join(f"**{_fmt(v)}**" for v in col_means)
        + " | |"
    )
    return "\n".join(rows)


def render_markdown(metrics: dict[str, dict]) -> str:
    lines = ["# Entailment ablation: arm comparison (m0-m5)", ""]

    missing = [a for a in ARMS if metrics[a]["dir"] is None]
    if missing:
        lines.append(f"_No output directory given for: {', '.join(missing)} -- reported as N/A below._")
        lines.append("")

    lines.append("## Per-arm metrics")
    lines.append("")
    lines.append(render_main_table(metrics))
    lines.append("")

    lines.append("## 2x3 main-effects breakdown")
    lines.append("")
    lines.append("Design: **aperture** in {meru, domain} x **negatives** in {none, reversed, batch}.")
    lines.append("Each cell is the single arm at that combination (no replication) -- row/column means are the main effects.")
    lines.append("")
    for key, label, _ in [("zero_shot_acc", "zero-shot acc (%)", ""), ("radial_ordering_acc", "radial ordering acc", "")]:
        lines.append(f"### {label}")
        lines.append("")
        lines.append(render_main_effects(metrics, key, label))
        lines.append("")

    return "\n".join(lines)


def main(_A: argparse.Namespace):
    arm_dirs = parse_arm_dirs(_A.arm)
    for arm in ARMS:
        if arm not in arm_dirs:
            logger.warning(f"No --arm given for {arm!r}; it will be reported as N/A.")
        elif not os.path.isdir(arm_dirs[arm]):
            logger.warning(f"{arm}={arm_dirs[arm]!r} is not a directory; it will be reported as N/A.")
            arm_dirs.pop(arm)

    metrics = collect_all_metrics(arm_dirs)
    md = render_markdown(metrics)

    with open(_A.output, "w") as f:
        f.write(md)
    logger.info(f"Wrote {_A.output}")
    print(md)


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
