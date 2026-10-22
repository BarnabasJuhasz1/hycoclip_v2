"""
Number 5 of the five-number geometry report, from a checkpoint + config:
the incremental R^2 of radius beyond cosine on a taxonomy-distance
regression, with a Mantel permutation p.

    python scripts/geometry_report_5.py --checkpoint CKPT.pth --train-config CFG.py

Separate from Numbers 1-4 because it needs a TAXONOMY, which the GRIT probe
sets do not carry: this extracts the cifar100_hier probe set (120 class
prompts) and scores against WordNet path distance. Numbers 1-4 run on the
GRIT probe set -- see scripts/geometry_report_1to4.py.

Paper setup (arXiv 2607.05268, Sec. 3.4 Eq. 4-6, Table 5): 100 CIFAR-100 fine
leaves, 4950 same-level pairs, d_tree ~ d_cos (+ |rho_i - rho_j|) with rho the
Lorentz spatial norm, Table 27 WordNet mapping, Mantel p. Those are the
defaults here (--scope leafonly --mapping paper --radius rho_sp).

The same cifar100_hier extraction also carries the paper's Number 4 relation
exactly (Table 30: 100 directed coarse -> fine pairs, pairing-shuffle null
preserving both level marginals, 10,000 permutations, one-sided z >= +1.6),
so that is reported here too. The GRIT Number 4 in geometry_report_1to4.py
is the box -> caption analogue (the paper's NG2 test, Table 31), not Table 30.

Extraction needs a GPU; the statistics are CPU-only. Pass --npz to reuse an
existing cifar100_hier extraction and skip the GPU step.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from geometry_report.cifar100_wordnet import MAPPINGS, tree_distance_matrix
from geometry_report.decomposition import number5_wordnet_report
from geometry_report.directed import delta_pair_stat, verdict_line_number4

_HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--checkpoint", default=None, help="Trained checkpoint (.pth).")
_AA("--train-config", default=None, help="Train config (.py or the saved config.yaml).")
_AA("--npz", default=None, help="Skip extraction and use this existing cifar100_hier .npz.")
_AA("--extract-out", default=None,
    help="Where to write the extraction. Default: geom_cifar100_hier_<run>.npz next to the checkpoint.")
_AA("--entity", default="full_text", help="Entity type to decompose (cifar100_hier has full_text only).")
_AA("--mapping", default="paper", choices=MAPPINGS,
    help="CIFAR-100 -> WordNet mapping. 'paper' = Table 27 (13 pinned classes, top-3 naive candidates "
         "for the rest); 'paper_naive' = Table 28's robustness check; 'manual'/'naive' = this repo's "
         "earlier all-pinned / top-1 mappings. See cifar100_wordnet.py.")
_AA("--scope", default="leafonly", choices=["leafonly", "allpairs"],
    help="'leafonly' = the paper's Table 5 setup (100 fine classes, 4950 same-level pairs). "
         "'allpairs' = 120 nodes incl. coarse, an extension beyond it.")
_AA("--radius", default="rho_sp", choices=["rho_sp", "d_geo"],
    help="'rho_sp' = the paper's |rho_i - rho_j| (Lorentz spatial norm); 'd_geo' = tangent norm (earlier runs).")
_AA("--R", type=int, default=10000, help="Mantel label-permutation repetitions.")
_AA("--r-directed", type=int, default=10000, help="Pairing-shuffle repetitions for the Table 30 Number 4.")
_AA("--dtree-cache-dir", default="output_validation",
    help="Cache the WordNet distance matrix here (building it is slow on this filesystem). '' disables.")
_AA("--mde-replicates", type=int, default=0,
    help="Plant-and-repermute replicates for the MDE. 0 (default) skips it -- the paper puts "
         "power analysis in its appendix, not in the five-number report.")
_AA("--seed", type=int, default=0)
_AA("--out", default=None, help="Report path (.txt). Default: <npz stem>_g5_<scope>_<mapping>.txt next to the npz.")


def extract(_A) -> str:
    if _A.checkpoint is None or _A.train_config is None:
        parser.error("--checkpoint and --train-config are required unless --npz is given")
    stem = os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint))) or "ckpt"
    out = _A.extract_out or os.path.join(os.path.dirname(os.path.abspath(_A.checkpoint)),
                                         f"geom_cifar100_hier_{stem}.npz")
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


def cached_tree_distance(sample_keys, mapping: str, cache_dir: str) -> np.ndarray:
    keys = np.array([str(k) for k in sample_keys], dtype=object)
    path = os.path.join(cache_dir, f"wordnet_dtree_{mapping}.npz") if cache_dir else None
    if path and os.path.exists(path):
        c = np.load(path, allow_pickle=True)
        if list(c["sample_key"]) == list(keys):
            print(f"[dtree] reusing {path}", flush=True)
            return c["D"]
        print(f"[dtree] {path} has a different key order -- rebuilding", flush=True)
    D = tree_distance_matrix(keys, mapping=mapping)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, sample_key=keys, D=D)
        print(f"[dtree] wrote {path}", flush=True)
    return D


def number4_table30(npz, R: int, seed: int) -> dict:
    """Paper Table 30 / Fig. 3: radial consistency of the 100 coarse -> fine
    pairs vs the pairing-shuffle null (strict child > parent, ties count 0)."""
    rho = np.asarray(npz["full_text/rho_sp"], dtype=np.float64)
    p_idx = np.asarray(npz["pair/coarse_entails_fine/parent_idx"], dtype=np.int64)
    c_idx = np.asarray(npz["pair/coarse_entails_fine/child_idx"], dtype=np.int64)
    st = delta_pair_stat(rho, p_idx, c_idx, R=R, seed=seed)
    st["verdict"] = verdict_line_number4(st["z"], st["delta"], null_std=st["null_std"],
                                         raw_rate=st["frac_correct"])
    return st


def main(_A):
    npz_path = _A.npz or extract(_A)
    npz = np.load(npz_path, allow_pickle=True)
    if f"{_A.entity}/spatial" not in npz.files:
        raise SystemExit(f"{npz_path} has no '{_A.entity}' entity -- is this a cifar100_hier extraction?")
    euclidean = str(npz["aperture_mode"]) == "euclidean"

    D_tree = cached_tree_distance(npz["sample_key"], _A.mapping, _A.dtree_cache_dir)
    res = number5_wordnet_report(npz, D_tree, entity=_A.entity, R=_A.R, seed=_A.seed,
                                 mde_replicates=_A.mde_replicates, mde_seed=_A.seed + 1,
                                 leaf_only=(_A.scope == "leafonly"), radius=_A.radius)
    n4 = None if euclidean else number4_table30(npz, R=_A.r_directed, seed=_A.seed)

    scope_note = ("leaf-only (100 fine classes, 4950 same-level pairs) -- comparable to the paper's Table 5"
                  if _A.scope == "leafonly" else
                  "all-pairs (120 nodes incl. 20 coarse, 7140 pairs) -- EXTENSION beyond Table 5")
    lines = [
        "# NUMBER 5 -- incremental R^2 of radius beyond cosine",
        "",
        f"npz: {npz_path}",
        f"checkpoint: {npz['checkpoint_path']} (iter {npz['checkpoint_iteration']})",
        f"curv={float(npz['curv']):.6f}  entity={_A.entity}  mapping={_A.mapping}  radius={_A.radius}  R={_A.R}",
        f"scope: {scope_note}",
        "",
        f"  taxonomy_r      = {res['taxonomy_pearson_r']:+.4f}",
        f"  R2_cos          = {res['r2_cos']:.4f}",
        f"  R2_norm_only    = {res['r2_norm_only']:.4f}" + ("   [N/A: Euclidean, unit-norm]" if euclidean else ""),
        f"  Delta_R2_norm   = {res['delta_r2_norm']:+.4f}  ({res['delta_r2_norm']*100:+.2f} pp)",
        f"  Mantel p        = {res['mantel_p_display']}",
        f"  (N={res['n']}, N_pairs={res['n_pairs']}, null {res['mantel_null_mean']:+.4f}"
        f"+-{res['mantel_null_std']:.4f}, R2_full={res['r2_full']:.4f})",
    ]
    if _A.mde_replicates:
        lines.append(f"  MDE (Delta_R2_norm) = {res['mde'].get('mde_delta_r2')}")
    lines += [
        "",
        "  Reading: Delta_R2_norm is the variance in taxonomy distance that pairwise radius",
        "  difference explains BEYOND cosine. Near zero with a non-significant Mantel p means",
        "  the taxonomy signal is angular, not radial. (Paper Table 5: <= 0.003, all p > 0.05.)",
        "",
        "# NUMBER 4 (paper Table 30 setup) -- CIFAR-100 coarse -> fine radial excess",
    ]
    if n4 is None:
        lines.append("  N/A: Euclidean checkpoint (unit norms make the ordering tie-degenerate)")
    else:
        lines += [
            f"  radial consistency = {n4['frac_correct']:.2%}   shuffle null = {n4['null_mean']:.2%} "
            f"+- {n4['null_std']:.2%}   Delta_pair = {n4['delta']*100:+.2f} pp   z = {n4['z']:+.2f}  "
            f"(n={n4['n']}, R={n4['R']})",
            f"  -> {n4['verdict']}   [one-sided detection z >= +1.6]",
        ]
    text = "\n".join(lines) + "\n"

    suffix = f"_g5_{_A.scope}_{_A.mapping}" + ("" if _A.radius == "rho_sp" else f"_{_A.radius}")
    out = _A.out or os.path.splitext(npz_path)[0] + suffix + ".txt"
    with open(out, "w") as f:
        f.write(text)
    payload = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()
               if not isinstance(v, np.ndarray) or v.size < 10000}
    payload["number4_table30"] = n4
    payload["settings"] = {"mapping": _A.mapping, "scope": _A.scope, "radius": _A.radius,
                           "R": _A.R, "r_directed": _A.r_directed, "seed": _A.seed}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(parser.parse_args())
