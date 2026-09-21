"""
Number 5 of the five-number geometry report, from a checkpoint + config:
the incremental R^2 of radius beyond cosine on a taxonomy-distance
regression, with a Mantel permutation p.

    python scripts/geometry_report_5.py --checkpoint CKPT.pth --train-config CFG.py

Separate from Numbers 1-4 because it needs a TAXONOMY, which the GRIT probe
sets do not carry: this extracts the cifar100_hier probe set (120 class
prompts) and scores against WordNet path distance. Numbers 1-4 run on the
GRIT probe set -- see scripts/geometry_report_1to4.py.

Extraction needs a GPU; the statistic itself is CPU-only. Pass --npz to
reuse an existing cifar100_hier extraction and skip the GPU step.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from geometry_report.cifar100_wordnet import tree_distance_matrix
from geometry_report.decomposition import number5_wordnet_report

_HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--checkpoint", default=None, help="Trained checkpoint (.pth).")
_AA("--train-config", default=None, help="Train config (.py or the saved config.yaml).")
_AA("--npz", default=None, help="Skip extraction and use this existing cifar100_hier .npz.")
_AA("--entity", default="full_text", help="Entity type to decompose (cifar100_hier has full_text only).")
_AA("--mapping", default="manual", choices=["manual", "naive"],
    help="CIFAR-100 -> WordNet synset mapping. 'manual' disambiguates 13 classes; see cifar100_wordnet.py.")
_AA("--scope", default="leafonly", choices=["leafonly", "allpairs"],
    help="'leafonly' = the paper's Table 5 setup (100 fine classes, 4950 same-level pairs). "
         "'allpairs' = 120 nodes incl. coarse, an extension beyond it.")
_AA("--R", type=int, default=10000, help="Mantel label-permutation repetitions.")
_AA("--mde-replicates", type=int, default=0,
    help="Plant-and-repermute replicates for the MDE. 0 (default) skips it -- the paper puts "
         "power analysis in its appendix, not in the five-number report.")
_AA("--seed", type=int, default=0)
_AA("--out", default=None, help="Report path (.txt). Default: <npz stem>_g5.txt next to the npz.")


def extract(_A) -> str:
    if _A.checkpoint is None or _A.train_config is None:
        parser.error("--checkpoint and --train-config are required unless --npz is given")
    stem = os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint))) or "ckpt"
    out = os.path.join(os.path.dirname(os.path.abspath(_A.checkpoint)), f"geom_cifar100_hier_{stem}.npz")
    if os.path.exists(out):
        print(f"[extract] reusing {out}", flush=True)
        return out
    cmd = [sys.executable, os.path.join(_HERE, "extract_embeddings.py"),
           "--checkpoint", _A.checkpoint, "--train_config", _A.train_config,
           "--probe-set-name", "cifar100_hier", "--n-samples", "1000",
           "--seed", str(_A.seed), "--out", out]
    print("[extract] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out


def main(_A):
    npz_path = _A.npz or extract(_A)
    npz = np.load(npz_path, allow_pickle=True)
    if f"{_A.entity}/spatial" not in npz.files:
        raise SystemExit(f"{npz_path} has no '{_A.entity}' entity -- is this a cifar100_hier extraction?")

    D_tree = tree_distance_matrix(npz["sample_key"], mapping=_A.mapping)
    res = number5_wordnet_report(npz, D_tree, entity=_A.entity, R=_A.R, seed=_A.seed,
                                 mde_replicates=_A.mde_replicates, mde_seed=_A.seed + 1,
                                 leaf_only=(_A.scope == "leafonly"))

    scope_note = ("leaf-only (100 fine classes, 4950 same-level pairs) -- comparable to the paper's Table 5"
                  if _A.scope == "leafonly" else
                  "all-pairs (120 nodes incl. 20 coarse, 7140 pairs) -- EXTENSION beyond Table 5")
    lines = [
        "# NUMBER 5 -- incremental R^2 of radius beyond cosine",
        "",
        f"npz: {npz_path}",
        f"checkpoint: {npz['checkpoint_path']} (iter {npz['checkpoint_iteration']})",
        f"curv={float(npz['curv']):.6f}  entity={_A.entity}  mapping={_A.mapping}  R={_A.R}",
        f"scope: {scope_note}",
        "",
        f"  taxonomy_r      = {res['taxonomy_pearson_r']:+.4f}",
        f"  R2_cos          = {res['r2_cos']:.4f}",
        f"  R2_norm_only    = {res['r2_norm_only']:.4f}",
        f"  Delta_R2_norm   = {res['delta_r2_norm']:+.4f}  ({res['delta_r2_norm']*100:+.2f} pp)",
        f"  Mantel p        = {res['mantel_p_display']}",
        f"  (N={res['n']}, N_pairs={res['n_pairs']}, null {res['mantel_null_mean']:+.4f}"
        f"+-{res['mantel_null_std']:.4f}, R2_full={res['r2_full']:.4f})",
    ]
    if _A.mde_replicates:
        lines.append(f"  MDE (Delta_R2_norm) = {res['mde'].get('mde_delta_r2')}")
    lines.append("")
    lines.append("  Reading: Delta_R2_norm is the variance in taxonomy distance that pairwise radius")
    lines.append("  difference explains BEYOND cosine. Near zero with a non-significant Mantel p means")
    lines.append("  the taxonomy signal is angular, not radial.")
    text = "\n".join(lines) + "\n"

    out = _A.out or os.path.splitext(npz_path)[0] + f"_g5_{_A.scope}_{_A.mapping}.txt"
    with open(out, "w") as f:
        f.write(text)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()
                   if not isinstance(v, np.ndarray) or v.size < 10000}, f, indent=2, default=float)
    print(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(parser.parse_args())
