"""
Graded cone margin for the four N3 relations, matched vs shuffled pairs:

    g(p, c) = 1 - Xi(p, c) / omega(p)

Xi = hycoclip.lorentz.oxy_angle(parent, child), omega = the parent's stored
aperture (`{parent}/aper` in the cmp_ARM .npz, the eta=1 value N3 compares
against). g > 0: child inside the parent's cone; g = 0: on the boundary;
g < 0: outside (g <= 0 <=> N3's viol_p2c). Pairs are loaded with N3's own
`geometry_report.violations._load_pair`, so matched pairs are exactly N3's.

Shuffled: one random derangement pi of the N children (fixed seed, no fixed
points, so no shuffled pair is a matched pair) -> pairs (p_i, c_pi(i)), with
omega taken from p_i. The same pi is used for all relations and all arms
(the arms share the same grit_native_1k sample keys; checked below).

AUC = P(g_matched > g_shuffled) over all N x N (matched, shuffled) pairs,
ties counted 1/2 (Mann-Whitney U / N^2).

    python scripts/cone_margin_g.py --arms c12 c12_hierchain ... --step 20k
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata

from hycoclip import lorentz as L
from geometry_report.violations import _load_pair, _pair_names

MATCHED_COLOR = "#2a78d6"    # categorical slot 1
SHUFFLED_COLOR = "#eb6834"   # categorical slot 2
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arms", nargs="+", required=True)
parser.add_argument("--step", default="20k")
parser.add_argument("--npz-dir", default="output_validation")
parser.add_argument("--out-dir", default="output_validation")
parser.add_argument("--seed", type=int, default=0)


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def auc_greater(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) + 0.5 P(a == b), via rank sums."""
    r = rankdata(np.concatenate([a, b]))
    return float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def relation_g(npz, pair_name: str, perm: np.ndarray) -> dict:
    p_ent, c_ent, p_sp, c_sp, p_aper, _ = _load_pair(npz, pair_name)
    curv = torch.tensor(float(npz["curv"]), dtype=torch.float64)
    xi_m = L.oxy_angle(p_sp, c_sp, curv)
    xi_s = L.oxy_angle(p_sp, c_sp[torch.as_tensor(perm)], curv)
    g_m = (1.0 - xi_m / p_aper).numpy()
    g_s = (1.0 - xi_s / p_aper).numpy()
    return {"parent": p_ent, "child": c_ent, "g_m": g_m, "g_s": g_s,
            "med_m": float(np.median(g_m)), "med_s": float(np.median(g_s)),
            "inside_m": float(np.mean(g_m > 0)), "inside_s": float(np.mean(g_s > 0)),
            "auc": auc_greater(g_m, g_s)}


def plot_arm(arm: str, res: dict, path: str) -> None:
    names = list(res)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), constrained_layout=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        r = res[name]
        lo = min(r["g_m"].min(), r["g_s"].min(), 0.0)
        hi = max(r["g_m"].max(), r["g_s"].max(), 0.0)
        bins = np.linspace(lo, hi, 50)
        for g, med, col, lab in ((r["g_m"], r["med_m"], MATCHED_COLOR, "matched (own child)"),
                                 (r["g_s"], r["med_s"], SHUFFLED_COLOR, "shuffled (derangement)")):
            ax.hist(g, bins=bins, histtype="step", linewidth=2, color=col, label=lab)
            ax.axvline(med, color=col, linewidth=1.5, linestyle="--")
        ax.axvline(0.0, color=INK_2, linewidth=1, linestyle=":")
        ax.text(0.0, 0.98, " cone boundary", transform=ax.get_xaxis_transform(), color=INK_2,
                fontsize=8, va="top", ha="left")
        ax.set_title(f"{name}: {r['parent']} → {r['child']}\n"
                     f"median g {r['med_m']:+.3f} / {r['med_s']:+.3f}   AUC = {r['auc']:.3f}",
                     fontsize=10, color=INK)
        ax.set_xlabel("g = 1 − Ξ(p, c) / ω(p)", color=INK_2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=8)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("pairs (of 1000)", color=INK_2)
    handles, labels = first.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=INK_2, linestyle="--", linewidth=1.5))
    labels.append("dashed = median (title: matched / shuffled)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{arm}: cone margin g, matched vs shuffled pairs (N=1000 GRIT, eta=1)", color=INK, fontsize=11)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(_A):
    ref_keys, perm, rows = None, None, []
    for arm in _A.arms:
        npz_path = os.path.join(_A.npz_dir, f"cmp_ARM_n1000_{arm}_{_A.step}.npz")
        npz = np.load(npz_path, allow_pickle=True)
        keys = [str(k) for k in npz["sample_key"]]
        if ref_keys is None:
            ref_keys, perm = keys, derangement(len(keys), _A.seed)
        elif keys != ref_keys:
            raise SystemExit(f"{npz_path}: sample keys differ from {_A.arms[0]} -- not the same 1000 samples")
        res = {name: relation_g(npz, name, perm) for name in _pair_names(npz)}
        png = os.path.join(_A.out_dir, f"cone_margin_g_{arm}_{_A.step}.png")
        plot_arm(arm, res, png)
        print(f"[cone_margin_g] {arm}: curv={float(npz['curv']):.3f} mode={npz['aperture_mode']} -> {png}")
        for name, r in res.items():
            rows.append((arm, name, r["med_m"], r["med_s"], r["auc"], r["inside_m"], r["inside_s"]))

    header = ("arm", "relation", "median_g_matched", "median_g_shuffled", "AUC", "inside_matched", "inside_shuffled")
    tsv = os.path.join(_A.out_dir, f"cone_margin_g_{_A.step}.tsv")
    with open(tsv, "w") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join([row[0], row[1]] + [f"{v:.4f}" for v in row[2:]]) + "\n")
    print("\t".join(header))
    for row in rows:
        print("\t".join([row[0], row[1]] + [f"{v:+.4f}" if i < 2 else f"{v:.4f}" for i, v in enumerate(row[2:])]))
    print(f"[cone_margin_g] wrote {tsv}")


if __name__ == "__main__":
    main(parser.parse_args())
