"""
cross_text raw / len-matched / len-residualized table over a set of arms'
existing grit_native_1k extractions (CPU only, no GPU):

    python scripts/cross_text_len_table.py --arms c11 c12 c14 c15 c16 c17 \
        --npz-pattern output_validation/cmp_ARM_n1000_{arm}_20k.npz \
        --out output_validation/cross_text_len_20k.tsv

See geometry_report/cross_text_len.py for the exact recipe (it reproduces the
m-series rows of output_validation/number4_report.md).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from geometry_report import cross_text_len as CT

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arms", nargs="+", required=True)
parser.add_argument("--npz-pattern", default="output_validation/cmp_ARM_n1000_{arm}_20k.npz")
parser.add_argument("--out", required=True, help="Output .tsv; a .json with full stats is written next to it.")
parser.add_argument("--R", type=int, default=10000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--mde-replicates", type=int, default=1000)


def main(_A):
    rows, full = [], {}
    for arm in _A.arms:
        path = _A.npz_pattern.format(arm=arm)
        npz = np.load(path, allow_pickle=True)
        triple = CT.cross_text_report(npz, R=_A.R, seed=_A.seed, mde_replicates=_A.mde_replicates)
        full[arm] = {"npz": path, "checkpoint_iteration": int(npz["checkpoint_iteration"]),
                     "curv": float(npz["curv"]), "variants": triple}
        for r in CT.tsv_rows(arm, triple):
            rows.append(r)
            print("\t".join(r), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(_A.out)) or ".", exist_ok=True)
    with open(_A.out, "w") as f:
        f.write("\t".join(CT.TSV_COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    with open(os.path.splitext(_A.out)[0] + ".json", "w") as f:
        json.dump(full, f, indent=1, default=float)
    print(f"wrote {_A.out}")


if __name__ == "__main__":
    main(parser.parse_args())
