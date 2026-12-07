"""
One table for round 1: one row per arm, built only from files the evaluation jobs wrote
(_jobs/round1_eval.sh), nothing recomputed except the g table, which uses
scripts/cone_margin_g.py's own functions on the cmp_ARM npz.

  cls      zero-shot classification, ImageNet and the 18-dataset mean, plus TIE / LCA / J / PH / RH,
           for scoring by distance (dist) and by angle (ang; cosine for a Euclidean CLIP model)
           [output_validation/eval_fixed/<arm>/eval_zero_shot_classification.json,
            eval_hierarchical_metrics.json -- the fixed scripts/evaluate.py, _jobs/eval_fixed.sh]
  ret      COCO / Flickr30k R@5 and the mean of the 8 recalls, dist and ang
           [output_validation/eval_fixed/<arm>/eval_zero_shot_retrieval.json]
  N1-N4    output_validation/g1to4_<arm>_20k.json; N5 cifar_hier_<arm>_20k_g5_leafonly_paper.json
  g        median g matched and matched-vs-shuffled AUC for the four GRIT relations
  E1-E3    output_validation/round1/{hyperlex,hierarcaps,crop_split,multi_parent}_<arm>.json
  curv     learned curvature in every saved checkpoint (round1/curv_checkpoints_<arm>.json)

    python scripts/round1_table.py --arms c12 c12_hierchain_floor c12_floor_fullcrop ...
    python scripts/round1_table.py --sections cls,ret --arms c12 clip ... --out <path>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone_margin_g import derangement, relation_g  # noqa: E402

PAIRS = ("text_image", "box_text_image", "cross_image", "cross_text")
ENTITIES = ("full_image", "box_image", "full_text", "box_text")
SHORT = {"text_image": "T>I", "box_text_image": "Tb>Ib", "cross_image": "Ib>I", "cross_text": "Tb>T",
         "full_image": "I", "box_image": "Ib", "full_text": "T", "box_text": "Tb"}
ALIAS = {"c12_hierchain_floor": "c12_floor", "c12_floor_fullcrop": "R1 fullcrop", "c12_floor_theta90": "R2 theta90",
         "c12_floor_learncurv": "R3 learncurv", "c12_floor_angcon": "R4 angcon",
         "c12_floor_norad": "A3 norad", "c12_floor_only": "A5 floor_only", "c12_floor_noscore": "A6 noscore",
         "c12_floor_orig": "A8 orig", "c12_floor_theta60": "T60 theta60",
         "c12_hierchain_undetach": "U1 undetach"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arms", nargs="+", required=True)
parser.add_argument("--ov", default="output_validation")
parser.add_argument("--out", default="output_validation/round1/round1_table")
parser.add_argument("--sections", default=None,
                    help="Comma-separated column groups to keep (cls, ret, N1, ..., E3, curv). Default: all.")

EVAL_MODES = ("dist", "ang")


def _json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def arm_row(arm: str, ov: str) -> dict:
    r1 = os.path.join(ov, "round1")
    row = {"arm": ALIAS.get(arm, arm)}
    ev = os.path.join(ov, "eval_fixed", arm)
    cls = {**(_json(os.path.join(ev, "eval_zero_shot_classification.json")) or {}),
           **(_json(os.path.join(ev, "eval_hierarchical_metrics.json")) or {})}
    ret = _json(os.path.join(ev, "eval_zero_shot_retrieval.json")) or {}
    for m in EVAL_MODES:
        for k in ("imagenet", "acc_mean", "TIE", "LCA", "J", "PH", "RH"):
            if f"{m}_{k}" in cls:
                row[f"cls_{m}_{k}"] = float(cls[f"{m}_{k}"])
    for m in EVAL_MODES:
        for k in ("coco_t2i_r5", "coco_i2t_r5", "flickr30k_t2i_r5", "flickr30k_i2t_r5", "recall_mean"):
            if f"{m}_{k}" in ret:
                row[f"ret_{m}_{k}"] = float(ret[f"{m}_{k}"])

    g14 = _json(os.path.join(ov, f"g1to4_{arm}_20k.json"))
    if g14:
        for e in ENTITIES:
            row[f"N1_u_sp_med_{SHORT[e]}"] = float(np.median(g14["number1"]["per_entity"][e]["u_sp"]))
        for e in ENTITIES:
            row[f"N2_aper_med_deg_{SHORT[e]}"] = float(np.degrees(np.median(g14["number2"]["per_entity"][e]["aper"])))
        row["N2_sat_max"] = max(g14["number2"]["per_entity"][e]["saturation_fraction"] for e in ENTITIES)
        for k in ("image", "text"):
            row[f"N2_aperAUC_box_wider_{k}"] = g14["number2"]["generality"][k]["aperture_auc_box_wider"]
        for p in PAIRS:
            row[f"N3_viol_p2c_{SHORT[p]}"] = g14["number3"]["pairs"][p]["eta1"]["viol_p2c"]
        for p in PAIRS:
            row[f"N3_z_{SHORT[p]}"] = g14["number3"]["pairs"][p]["eta1"]["z"]
        for p in PAIRS:
            row[f"N4_z_{SHORT[p]}"] = g14["number4"]["number4"][p]["z"]
    g5 = _json(os.path.join(ov, f"cifar_hier_{arm}_20k_g5_leafonly_paper.json"))
    if g5:
        row["N5_r2_cos"] = g5["r2_cos"]
        row["N5_dr2_norm"] = g5["delta_r2_norm"]
        row["N5_mantel_p"] = g5["mantel_p"]
        row["N5_taxonomy_r"] = g5["taxonomy_pearson_r"]
        row["N5_T30_z"] = g5["number4_table30"]["z"]

    npz_path = os.path.join(ov, f"cmp_ARM_n1000_{arm}_20k.npz")
    if os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        perm = derangement(len(npz["sample_key"]), 0)
        for p in PAIRS:
            g = relation_g(npz, p, perm)
            row[f"g_med_{SHORT[p]}"] = g["med_m"]
            row[f"g_AUC_{SHORT[p]}"] = g["auc"]

    hl = _json(os.path.join(r1, f"hyperlex_{arm}.json"))
    if hl:
        row["E1_hyperlex_rho_all"], row["E1_hyperlex_rho_nouns"] = hl["rho_all"], hl["rho_nouns"]
    hc = _json(os.path.join(r1, f"hierarcaps_{arm}.json"))
    if hc:
        row["E1_hierarcaps_AUC"] = hc["auc"]
    cs = _json(os.path.join(r1, f"crop_split_{arm}.json"))
    if cs:
        for rel in ("cross_image", "box_text_image"):
            for b, s in cs["relations"][rel].items():
                if b == "all":
                    continue
                for k, name in (("viol", "viol"), ("median_g_m", "gmed"), ("auc", "AUC")):
                    row[f"E2_{SHORT[rel]}_{b}_{name}"] = s[k]
    mp = _json(os.path.join(r1, f"multi_parent_{arm}.json"))
    if mp:
        for kind, tag in (("image_crops", "img"), ("caption_box_texts", "cap")):
            s = mp[kind]
            for k in ("frac_inside_all", "frac_inside_some", "frac_inside_none", "median_alpha_deg",
                      "median_omega_sum_deg", "frac_alpha_lt_omega_sum", "median_angle_to_mean_deg",
                      "median_min_angle_deg", "frac_mean_closer"):
                row[f"E3_{tag}_{k}"] = s[k]
    cv = _json(os.path.join(r1, f"curv_checkpoints_{arm}.json"))
    if cv and len(set(round(v, 6) for v in cv.values())) > 1:
        row["curv_by_ckpt"] = " ".join(f"{int(k) // 1000}k:{v:.4f}" for k, v in sorted(cv.items(), key=lambda kv: int(kv[0])))
    return row


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def main(_A):
    rows = [arm_row(a, _A.ov) for a in _A.arms]
    # Columns in the order arm_row adds them (cls, ret, N1-N5, g, E1-E3, curv).
    cols = ["arm"]
    for r in rows:
        cols += [k for k in r if k not in cols]
    if _A.sections:
        keep = set(_A.sections.split(","))
        cols = ["arm"] + [c for c in cols[1:] if c.split("_")[0] in keep]
    os.makedirs(os.path.dirname(_A.out), exist_ok=True)
    with open(_A.out + ".tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(fmt(r.get(c, "n/a")) for c in cols) + "\n")
    # markdown: same rows, one block of columns per group
    blocks = {}
    for c in cols[1:]:
        blocks.setdefault(c.split("_")[0], []).append(c)
    with open(_A.out + ".md", "w") as f:
        for name, bc in blocks.items():
            f.write(f"\n### {name}\n\n| arm | " + " | ".join(c[len(name) + 1:] for c in bc) + " |\n")
            f.write("|" + "---|" * (len(bc) + 1) + "\n")
            for r in rows:
                f.write(f"| {r['arm']} | " + " | ".join(fmt(r.get(c, "n/a")) for c in bc) + " |\n")
    print(open(_A.out + ".md").read())
    print(f"wrote {_A.out}.tsv / .md")


if __name__ == "__main__":
    main(parser.parse_args())
