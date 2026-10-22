"""
Zero-shot COCO / Flickr30k retrieval with several scoring rules on the SAME
embeddings, so distance-based and angle-only retrieval can be compared on one
checkpoint.

    python scripts/eval_retrieval_modes.py \
        --config <run>/config.yaml --checkpoint <run>/checkpoint_00020000.pth \
        --arm <name> --modes dist,ang,radial --out output_validation/retrieval_modes.tsv

Everything except the score matrix is reused from the existing retrieval eval
(hycoclip/evaluation/retrieval.py + configs/eval_zero_shot_retrieval.py):
datasets / splits / data_dir / image size / ks come from that eval config,
encoding is `retrieval._encode_dataset` (encode_image / encode_text with
project=True, all captions of each image), and R@k is `retrieval._compute_recall`.

Scores (S[q, c], higher = better), computed on CPU in float64 from the spatial
components x~ (time component x0 = sqrt(1/kappa + |x~|^2) is implicit):
  dist   : -d_L(q, c) via lorentz.pairwise_dist (eps=1e-7). Run on CPU tensors on
           purpose: lorentz.py's @torch.autocast(device_type="cuda", dtype=float32)
           decorators would downcast float64 matmuls on GPU, but leave CPU ops alone.
  ang    : cosine of the spatial components, radius ignored.
  radial : -|u(q) - u(c)|, u(x) = asinh(sqrt(kappa) |x~|), angle ignored (diagnostic).
  dot    : q~ . c~, the score the existing eval ACTUALLY applies to models2 models:
           retrieval.py tests isinstance(model, hycoclip.models.HyCoCLIP/MERU), which
           hycoclip.models2 classes fail, so it falls back to `queries @ feats.T`.
           Kept so --check can reproduce the numbers that eval wrote.
Rows are ranked with a stable descending sort (ties -> lower candidate index first).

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

from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.retrieval import ZeroShotRetrievalEvaluator, _compute_recall, _encode_dataset
from hycoclip.utils.checkpointing import CheckpointManager

MODES = ("dist", "ang", "radial", "dot")

# c12 @ 20k, from output/training/c12/eval_zero_shot_retrieval.json (existing eval).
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
_AA("--chunk", type=int, default=1024, help="Queries per score-matrix chunk.")
_AA("--check", action="store_true",
    help="Only run mode 'dist' (plus 'dot', the existing eval's actual code path), print the 8 "
         f"recalls and compare with the c12@20k reference {CHECK_REF_C12}. Writes nothing.")


def score_fn(mode: str, kappa: float):
    """Return f(q, c) -> S of shape (len(q), len(c)), float64, higher = better."""
    kappa_t = torch.tensor(kappa, dtype=torch.float64)
    if mode == "dist":
        return lambda q, c: -L.pairwise_dist(q, c, kappa_t, eps=1e-7)
    if mode == "ang":
        def _ang(q, c):
            qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cn = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return qn @ cn.T
        return _ang
    if mode == "radial":
        def _rad(q, c):
            return -(u_of(q, kappa)[:, None] - u_of(c, kappa)[None, :]).abs()
        return _rad
    if mode == "dot":
        return lambda q, c: q @ c.T
    raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")


def u_of(x: torch.Tensor, kappa: float) -> torch.Tensor:
    return torch.asinh(np.sqrt(kappa) * x.norm(dim=-1))


def rank(query_ids, query_feats, cand_ids, cand_feats, score, chunk: int, keep: int) -> dict[int, list[int]]:
    """{query_id: [top-`keep` candidate ids, best first]}, same structure the existing eval
    builds. The full row is stable-sorted, then truncated: _compute_recall only reads the
    first K entries, so keeping max(ks) gives identical recalls at a fraction of the memory."""
    out = {}
    for _ids, _q in zip(query_ids.split(chunk), query_feats.split(chunk)):
        S = score(_q, cand_feats)
        order = torch.sort(S, dim=1, descending=True, stable=True).indices[:, :keep]
        for _id, _c in zip(_ids, cand_ids[order]):
            out[_id.item()] = _c.tolist()
    return out


def recalls_for(enc: dict, dname: str, score, ks, chunk: int) -> dict[str, float]:
    """Same keys and order as ZeroShotRetrievalEvaluator: t2i r@ks, then i2t r@ks."""
    image_ids = torch.tensor(enc["image_ids"])
    text_ids = torch.tensor(enc["text_ids"])
    keep = max(ks)
    t2i = rank(text_ids, enc["text_feats"], image_ids, enc["image_feats"], score, chunk, keep)
    i2t = rank(image_ids, enc["image_feats"], text_ids, enc["text_feats"], score, chunk, keep)
    res = {}
    for k in ks:
        res[f"{dname}_t2i_r{k}"] = _compute_recall(t2i, enc["text_to_image_gt"], k)
    for k in ks:
        res[f"{dname}_i2t_r{k}"] = _compute_recall(i2t, enc["image_to_text_gt"], k)
    return res


def u_stats(enc: dict, dname: str, kappa: float) -> dict[str, float]:
    res = {}
    for tag, key in (("cap", "text_feats"), ("img", "image_feats")):
        u = u_of(enc[key], kappa).numpy()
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
    kappa = float(model.curv.exp().item())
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
        score = score_fn(mode, kappa)
        rec = {}
        for dname in datasets:
            rec.update(recalls_for(encoded[dname], dname, score, ks, _A.chunk))
        recall_keys = list(rec.keys())
        row = {"arm": arm, "step": step, "mode": mode, **rec, "recall_mean": float(np.mean(list(rec.values())))}
        row.update(ustats)
        rows.append(row)

    if _A.check:
        for row in rows:
            vals = [row[k] for k in recall_keys]
            diff = max(abs(a - b) for a, b in zip(vals, CHECK_REF_C12))
            label = ("dist  (Lorentz distance)" if row["mode"] == "dist"
                     else "dot   (existing eval's actual code path for models2 models)")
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
