"""
One round-2 table: a row per model, seeds pooled as mean +- std (sample std, ddof=1; n in the row),
built only from files the evaluation jobs wrote:

  ImageNet, 18-ds mean, TIE, R@ mean   output_validation/eval_fixed/<label>/ (fixed evaluator;
                                       dist for hyperbolic models, ang = cosine for CLIP)
  HL g / HL cos                        HyperLex Spearman rho, all pairs     round2/hyperlex_<label>.json
  HC P / R / d_corr                    HierarCaps paper protocol (root = origin for hyperbolic models,
                                       "" for CLIP)                         round2/hierarcaps_paper_<label>.json
  HC AUC g / cos / du                  HierarCaps test_expanded pos-vs-neg  round2/hierarcaps_split_<label>.json
  C100-20, E13, E30 (direct / f2c)     coarse-label zero-shot accuracy      round2/coarse_cls_<label>.json

    python scripts/round2_table.py            -> output_validation/round2/round2_table.{md,tsv}
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

# Step-by-step table: the baseline, then one change per row.
STEP_ROWS = [
    ("hycoclip_vanila (20k schedule)", ["hycoclip_vanila_20k"]),
    ("c16: + domain cones, fixed c=0.5", ["c16"]),
    ("c12: + batch negatives", ["c12", "c12_s1", "c12_s2"]),
    ("c12_hierchain: + hierarchy chain", ["c12_hierchain"]),
    ("U1: + undetached aperture in L_neg", ["c12_hierchain_undetach", "c12_hierchain_undetach_s1",
                                           "c12_hierchain_undetach_s2"]),
    ("c12_undetach: c12 + undetach, no hierarchy", ["c12_undetach"]),
]
STEP_COLS = ["ImageNet", "18-ds mean", "TIE", "R@ mean", "HL g", "HL cos", "HC P", "HC R", "HC AUC g",
             "C100-20 direct", "E13 direct", "E30 direct"]

# row name -> eval labels (seeds) of that model
ROWS = [
    ("hycoclip_vanila_20k", ["hycoclip_vanila_20k"]),
    ("clip_20k", ["clip_20k"]),
    ("c16", ["c16"]),
    ("c12", ["c12", "c12_s1", "c12_s2"]),
    ("c12_undetach", ["c12_undetach"]),
    ("c12_hierchain", ["c12_hierchain"]),
    ("c12_floor", ["c12_hierchain_floor"]),
    ("A5 floor_only", ["c12_floor_only"]),
    ("U1 undetach", ["c12_hierchain_undetach", "c12_hierchain_undetach_s1", "c12_hierchain_undetach_s2"]),
    ("U1_noscore", ["c12_hierchain_undetach_noscore"]),
    ("U1_norad", ["c12_hierchain_undetach_norad"]),
    ("U1_orig", ["c12_hierchain_undetach_orig"]),
    ("c12_deep", ["c12_deep"]),
    ("c15_deep", ["c15_deep"]),
    ("hycoclip_vanila 20k*", ["hycoclip_vanila"]),
    ("clip 20k*", ["clip"]),
    ("c12_90k", ["c12_full90k"]),
    ("U1_90k", ["c12_hierchain_undetach_full90k"]),
    ("hycoclip_vanila_90k", ["hycoclip_vanila_90k"]),
    ("clip_90k", ["clip_90k"]),
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ov", default="output_validation")
parser.add_argument("--out", default="output_validation/round2/round2_table")


def _json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def metrics(label: str, ov: str) -> dict:
    """Every column of one checkpoint (missing files -> missing keys)."""
    ev, r2 = os.path.join(ov, "eval_fixed", label), os.path.join(ov, "round2")
    cls = {**(_json(os.path.join(ev, "eval_zero_shot_classification.json")) or {}),
           **(_json(os.path.join(ev, "eval_hierarchical_metrics.json")) or {})}
    ret = _json(os.path.join(ev, "eval_zero_shot_retrieval.json")) or {}
    m = "dist" if "dist_imagenet" in cls else "ang"
    out = {}
    for col, src, key in (("ImageNet", cls, "imagenet"), ("18-ds mean", cls, "acc_mean"), ("TIE", cls, "TIE"),
                          ("R@ mean", ret, "recall_mean")):
        if f"{m}_{key}" in src:
            out[col] = float(src[f"{m}_{key}"])
    hl = _json(os.path.join(r2, f"hyperlex_{label}.json"))
    if hl:
        for r in ("g", "cos"):
            if f"rho_all_{r}" in hl:
                out[f"HL {r}"] = hl[f"rho_all_{r}"]
    hp = _json(os.path.join(r2, f"hierarcaps_paper_{label}.json"))
    if hp:
        root = hp["origin"] if "origin" in hp else hp["empty"]
        out["HC P"], out["HC R"], out["HC d_corr"] = root["precision"], root["recall"], root["d_corr"]
    hs = _json(os.path.join(r2, f"hierarcaps_split_{label}.json"))
    if hs:
        for s in ("g", "cos", "du"):
            if f"auc_{s}" in hs:
                out[f"HC AUC {s}"] = hs[f"auc_{s}"]
    cc = _json(os.path.join(r2, f"coarse_cls_{label}.json"))
    if cc:
        for k, tag in (("cifar100_coarse", "C100-20"), ("breeds_entity13", "E13"), ("breeds_entity30", "E30")):
            out[f"{tag} direct"], out[f"{tag} f2c"] = cc[k]["direct"], cc[k]["fine2coarse"]
    return out


COLS = ["ImageNet", "18-ds mean", "TIE", "R@ mean", "HL g", "HL cos", "HC P", "HC R", "HC d_corr",
        "HC AUC g", "HC AUC cos", "HC AUC du", "C100-20 direct", "C100-20 f2c", "E13 direct", "E13 f2c",
        "E30 direct", "E30 f2c"]


def fmt(vals: list[float]) -> str:
    if not vals:
        return ""
    digits = 2 if max(abs(v) for v in vals) >= 10 else 3
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"


def table(rows, cols, ov):
    md = ["| model | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    tsv = ["\t".join(["model", "n", "labels"] + cols)]
    for name, labels in rows:
        per = [metrics(lb, ov) for lb in labels]
        have = [lb for lb, p in zip(labels, per) if p]
        cells = [fmt([p[c] for p in per if c in p]) for c in cols]
        md.append(f"| {name} | {len(have)} | " + " | ".join(cells) + " |")
        tsv.append("\t".join([name, str(len(have)), ",".join(have)] + cells))
    return md, tsv


def main(_A):
    step_md, step_tsv = table(STEP_ROWS, STEP_COLS, _A.ov)
    all_md, all_tsv = table(ROWS, COLS, _A.ov)
    os.makedirs(os.path.dirname(_A.out), exist_ok=True)
    note = ("\nn = seeds found; ± = sample std over seeds. Scores: dist for hyperbolic models, cosine for CLIP. "
            "TIE: lower is better. HL = HyperLex Spearman rho (all pairs); HC P/R = HierarCaps paper protocol "
            "(root = origin; CLIP: \"\"); HC AUC = test_expanded pos vs neg; C100-20 / E13 / E30 = coarse-label "
            "zero-shot accuracy (%), direct = coarse names, f2c = fine classes mapped to coarse.\n"
            "*20k checkpoints of a 90k schedule (LR not annealed).\n")
    text = ("## Step by step\n\n" + "\n".join(step_md) + "\n\n## All models\n\n" + "\n".join(all_md) + "\n" + note)
    with open(_A.out + ".md", "w") as f:
        f.write(text)
    with open(_A.out + ".tsv", "w") as f:
        f.write("\n".join(step_tsv) + "\n\n" + "\n".join(all_tsv) + "\n")
    print(text)
    print(f"wrote {_A.out}.md / .tsv")


if __name__ == "__main__":
    main(parser.parse_args())
