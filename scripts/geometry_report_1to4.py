"""
Numbers 1-4 of the five-number geometry report, from a checkpoint + config.

    python scripts/geometry_report_1to4.py --checkpoint CKPT.pth --train-config CFG.py

  1 operating point   geometry_report.operating_point   sqrt(c)*rho distribution
  2 saturation        geometry_report.saturation        aperture vs its own ceiling
  3 violations        geometry_report.violations        directed-cone rates, both directions
  4 radial excess     geometry_report.directed          Delta_pair / z vs pairing-shuffle null

Number 5 needs a taxonomy probe set -- see scripts/geometry_report_5.py.
Extraction needs a GPU; the four numbers themselves are CPU-only. Pass
--npz to reuse an existing extraction and skip the GPU step.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from geometry_report import directed as G4
from geometry_report import operating_point as G1
from geometry_report import saturation as G2
from geometry_report import violations as G3

_HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--checkpoint", default=None, help="Trained checkpoint (.pth).")
_AA("--train-config", default=None, help="Train config (.py or the saved config.yaml).")
_AA("--npz", default=None, help="Skip extraction and use this existing .npz instead.")
_AA("--probe-set-name", default="grit_native_1k")
_AA("--probe-set", default="datasets/train/GRIT/tar_fitted/02050.tar")
_AA("--n-samples", type=int, default=1000)
_AA("--seed", type=int, default=0)
_AA("--out", default=None, help="Report path (.txt). Default: <npz stem>_g1to4.txt next to the npz.")
_AA("--r-violations", type=int, default=2000, help="Shuffle-null repetitions for Number 3.")
_AA("--r-directed", type=int, default=10000, help="Shuffle-null repetitions for Number 4.")
_AA("--mde-replicates", type=int, default=0,
    help="Number 4: plant-and-repermute replicates for the minimum detectable "
         "Delta_pair. 0 = off (power analysis is Appendix F.1, not the report).")
_AA("--length-controls", action="store_true",
    help="Number 4: add the length-matched / length-residualized sensitivity checks.")


def extract(_A) -> str:
    """Run scripts/extract_embeddings.py (needs a GPU) and return the npz path."""
    if _A.checkpoint is None or _A.train_config is None:
        parser.error("--checkpoint and --train-config are required unless --npz is given")
    stem = os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint))) or "ckpt"
    out = os.path.join(os.path.dirname(os.path.abspath(_A.checkpoint)),
                       f"geom_{_A.probe_set_name}_n{_A.n_samples}_{stem}.npz")
    if os.path.exists(out):
        print(f"[extract] reusing {out}", flush=True)
        return out
    cmd = [sys.executable, os.path.join(_HERE, "extract_embeddings.py"),
           "--checkpoint", _A.checkpoint, "--train_config", _A.train_config,
           "--probe-set-name", _A.probe_set_name, "--probe-set", _A.probe_set,
           "--n-samples", str(_A.n_samples), "--seed", str(_A.seed), "--out", out]
    print("[extract] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out


def main(_A):
    npz_path = _A.npz or extract(_A)
    npz = np.load(npz_path, allow_pickle=True)

    head = (f"npz: {npz_path}\n"
            f"checkpoint: {npz['checkpoint_path']} (iter {npz['checkpoint_iteration']})\n"
            f"config: {npz['train_config_path']}\n"
            f"probe: {npz['probe_set_name']}  n={len(npz['sample_id'])}  seed={npz['seed']}\n"
            f"curv={float(npz['curv']):.6f}  aperture_mode={npz['aperture_mode']}  "
            f"K_or_rho_min={float(npz['K_or_rho_min'])}  "
            f"theta_max={float(npz['theta_max_at_this_checkpoint']):.4f}")

    r1 = G1.build_report(npz)
    r2 = G2.build_report(npz)
    r3 = G3.build_report(npz, R=_A.r_violations, seed=_A.seed)
    r4 = G4.build_report(npz, R=_A.r_directed, seed=_A.seed, length_controls=_A.length_controls,
                     mde_replicates=_A.mde_replicates)

    text = "\n\n".join([
        head,
        "==================== NUMBER 1: operating point ====================\n" + G1.format_report(r1),
        "==================== NUMBER 2: saturation ====================\n" + G2.format_report(r2),
        f"==================== NUMBER 3: violations (R={_A.r_violations}) ====================\n"
        + G3.format_report(r3),
        f"==================== NUMBER 4: radial excess (R={_A.r_directed}) ====================\n"
        + G4.format_report(r4),
    ]) + "\n"

    out = _A.out or os.path.splitext(npz_path)[0] + "_g1to4.txt"
    with open(out, "w") as f:
        f.write(text)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(_jsonable({"number1": r1, "number2": r2, "number3": r3, "number4": r4}), f, indent=2)
    print(text)
    print(f"wrote {out}")


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


if __name__ == "__main__":
    main(parser.parse_args())
