"""
Zero-shot COCO / Flickr30k retrieval with several scoring rules on the SAME
embeddings, so distance-based and angle-only retrieval can be compared on one
checkpoint.

    python scripts/eval_retrieval_modes.py \
        --config <run>/config.yaml --checkpoint <run>/checkpoint_00020000.pth \
        --arm <name> --modes dist,ang,radial --out output_validation/retrieval_modes.tsv

Everything is the retrieval evaluator's own code (hycoclip/evaluation/retrieval.py +
configs/eval_zero_shot_retrieval.py), so `dist` here and `scripts/evaluate.py
--config configs/eval_zero_shot_retrieval.py` give identical numbers: datasets /
splits / data_dir / image size / ks come from that eval config, encoding is
`retrieval._encode_dataset` (project=True, all captions of each image), recalls are
`retrieval.recalls`, and the scores and stable ranking are
`hycoclip.evaluation.scoring` (dist, ang, radial, dot; see that module). Hyperbolic
models only. What this script adds: the diagnostic modes, the u statistics, and --check.

  dot    : q~ . c~, the score evaluate.py applied to every hycoclip.models2 model before
           2026-10-22 (retrieval.py tested isinstance against hycoclip.models only and fell
           back to `queries @ feats.T`). Kept so --check can reproduce those old numbers.

u statistics (median / p5 / p95 of u = asinh(sqrt(kappa) |x~|), the geodesic
convention, NOT the geometry report's u_sp = sqrt(kappa) rho) are written once
per checkpoint, for COCO / Flickr captions and images separately.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import os

import numpy as np
import torch
import torchvision.transforms as T

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.retrieval import ZeroShotRetrievalEvaluator, _encode_dataset, recalls
from hycoclip.utils.checkpointing import CheckpointManager

MODES = S.MODES["hyperbolic"]

# c12 @ 20k, from output/training/c12/eval_zero_shot_retrieval.json (pre-fix evaluate.py = mode dot).
CHECK_REF_C12 = [32.1, 43.0, 43.2, 55.2, 54.4, 66.1, 66.7, 76.5]
CHECK_TOL = 0.1

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--config", required=True, help="Train config of the run (config.yaml or configs/fixed/<arm>.py).")
_AA("--checkpoint", required=True, help="Checkpoint (.pth).")
_AA("--arm", default=None, help="Arm name for the TSV. Default: the checkpoint's parent directory name.")
_AA("--modes", default="dist,ang,radial", help=f"Comma-separated subset of {','.join(MODES)}.")
_AA("--out", default="output_validation/retrieval_modes.tsv", help="TSV to append to.")
_AA("--eval-config", default="configs/eval_zero_shot_retrieval.py",
    help="Existing retrieval eval config; datasets, data_dir, image_size (and ks) are read from it.")
_AA("--chunk", type=int, default=S.RET_CHUNK, help="Queries per score-matrix chunk.")
_AA("--check", action="store_true",
    help="Only run mode 'dist' (plus 'dot', the existing eval's actual code path), print the 8 "
         f"recalls and compare with the c12@20k reference {CHECK_REF_C12}. Writes nothing.")


def u_stats(enc: dict, dname: str, kappa: float) -> dict[str, float]:
    res = {}
    for tag, key in (("cap", "text_feats"), ("img", "image_feats")):
        u = S.u_of(enc[key], kappa).numpy()
        res[f"{dname}_{tag}_u_median"] = float(np.median(u))
        res[f"{dname}_{tag}_u_p5"] = float(np.percentile(u, 5))
        res[f"{dname}_{tag}_u_p95"] = float(np.percentile(u, 95))
    return res


def append_tsv(path: str, rows: list[dict]) -> None:
    header = list(rows[0].keys())
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path) as f:
            old = f.readline().rstrip("\n").split("\t")
        if old != header:
            raise SystemExit(f"{path} has a different header -- refusing to append.\n"
                             f"  file: {old}\n  new : {header}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter="\t")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main(_A):
    modes = ["dist", "dot"] if _A.check else [m.strip() for m in _A.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            parser.error(f"unknown mode {m!r}; choose from {MODES}")

    # Same eval settings as the existing retrieval eval.
    ev = LazyConfig.load(_A.eval_config).evaluator
    ks = list(ev.get("ks", inspect.signature(ZeroShotRetrievalEvaluator).parameters["ks"].default))
    datasets = list(ev.datasets)
    data_dir = os.path.abspath(ev.data_dir)
    image_size = ev.image_size
    image_transform = T.Compose([T.Resize((image_size, image_size), T.InterpolationMode.BICUBIC), T.ToTensor()])

    # Same model loading as scripts/evaluate.py.
    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    model = LazyFactory.build_model(LazyConfig.load(_A.config), device).eval()
    step = CheckpointManager(model=model).load(_A.checkpoint)
    if S.embedding_space(model) != "hyperbolic":
        raise SystemExit(f"{type(model).__name__} is Euclidean: use scripts/evaluate.py (mode ang = cosine).")
    kappa = S.curvature(model)
    arm = _A.arm or os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint)))
    print(f"[eval_retrieval_modes] arm={arm} step={step} kappa={kappa:.6f} model={type(model).__module__}."
          f"{type(model).__name__} datasets={datasets} ks={ks} modes={modes}", flush=True)

    encoded = {}
    for dname in datasets:
        loader = DatasetCatalog.build(dname, data_dir, "test", image_transform)
        enc = _encode_dataset(loader, model)
        enc["image_feats"] = enc["image_feats"].double()   # CPU float64 from here on
        enc["text_feats"] = enc["text_feats"].double()
        encoded[dname] = enc

    ustats = {}
    for dname in datasets:
        ustats.update(u_stats(encoded[dname], dname, kappa))

    rows, recall_keys = [], []
    for mode in modes:
        score = S.score_fn(mode, kappa)
        rec = {}
        for dname in datasets:
            rec.update(recalls(encoded[dname], dname, score, ks, _A.chunk))
        recall_keys = list(rec.keys())
        row = {"arm": arm, "step": step, "mode": mode, **rec, "recall_mean": float(np.mean(list(rec.values())))}
        row.update(ustats)
        rows.append(row)

    if _A.check:
        for row in rows:
            vals = [row[k] for k in recall_keys]
            diff = max(abs(a - b) for a, b in zip(vals, CHECK_REF_C12))
            label = ("dist  (Lorentz distance)" if row["mode"] == "dist"
                     else "dot   (pre-fix evaluate.py code path for models2 models)")
            print(f"[check] {label}: " + " ".join(f"{v:.1f}" for v in vals))
            print(f"        vs c12@20k ref " + " ".join(f"{v:.1f}" for v in CHECK_REF_C12)
                  + f"  max|diff|={diff:.2f}  -> {'PASS' if diff <= CHECK_TOL + 1e-9 else 'FAIL'}"
                  + ("" if arm == "c12" else f"  (reference is for c12; this arm is {arm})"))
        return

    append_tsv(_A.out, rows)
    print("\t".join(rows[0].keys()))
    for row in rows:
        print("\t".join(fmt(v) for v in row.values()))
    print(f"[eval_retrieval_modes] appended {len(rows)} row(s) to {_A.out}", flush=True)


if __name__ == "__main__":
    main(parser.parse_args())
