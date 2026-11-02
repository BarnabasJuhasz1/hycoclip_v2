"""
Zero-shot classification (all columns of configs/eval_zero_shot_classification.py)
plus the ImageNet hierarchical metrics (TIE, LCA, J, PH, RH of
configs/eval_hierarchical_metrics.py), with several scoring rules on the SAME
image and class embeddings.

    python scripts/eval_zeroshot_modes.py \
        --config <run>/config.yaml --checkpoint <run>/checkpoint_00020000.pth \
        --arm <name> --modes dist,ang,radial --out output_validation/zeroshot_modes.tsv

Everything is the evaluators' own code, so `--classifier hyperbolic --modes dist`
here and scripts/evaluate.py (configs/eval_zero_shot_classification.py and
configs/eval_hierarchical_metrics.py) give identical numbers: datasets / prompts /
data_dir / image transform / batch size come from the evaluators (instantiated from
their configs), image encoding is `ZeroShotClassificationEvaluator._encode_images`,
accuracy is `classification.macro_accuracy` (torchmetrics' macro / mean per-class
accuracy), the hierarchical metrics are `hierarchical_metrics.ImageNetHierarchy`, and
class embeddings, scores and predictions are `hycoclip.evaluation.scoring` (see that
module for dist / ang / radial). Hyperbolic models only. What this script adds: the
radial mode, the "existing" classifier, the u statistics, and --check.

Class embeddings (`scoring.class_embeddings`):
  --classifier hyperbolic (default): tangent-space prompt mean -> * textual_alpha.exp()
      -> losses.enforce_domain -> exp_map0, as evaluate.py now does. Valid for all modes.
  --classifier existing: normalize(mean(normalize(encode_text(prompts, project=False)))),
      what evaluate.py used for every hycoclip.models2 model before 2026-10-22
      (classification.py tested isinstance against hycoclip.models only, so models2
      models took the CLIP branch; score x~ . class, i.e. angle-only). Unit-norm
      Euclidean vectors, so only mode "ang" is meaningful (others refused).

--check runs (a) classifier=existing + ang, which reproduces the pre-fix stored
numbers, compared against the c12@20k reference, and (b) classifier=hyperbolic + dist,
the Lorentz protocol.

Extra statistics (hyperbolic classifier, per dataset) go to <out>_ustats.tsv:
median / p5 / p95 of the class embeddings' u, and the Spearman correlation
between a class's u and its per-class accuracy under "dist" (classes with no
test images excluded).
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch
from hydra.utils import instantiate
from scipy.stats import spearmanr
from torchmetrics.classification import MulticlassAccuracy

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.class_names import CLASS_NAMES
from hycoclip.evaluation.classification import macro_accuracy
from hycoclip.evaluation.hierarchical_metrics import ImageNetHierarchy
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

MODES = ("dist", "ang", "radial")
CLASSIFIERS = ("hyperbolic", "existing")
ENSEMBLE = {"hyperbolic": "tangent", "existing": "euclidean"}
HIER_KEYS = ImageNetHierarchy.KEYS

# c12 @ 20k, pre-fix evaluate.py (eval_zero_shot_classification.json + the hierarchical-metrics
# log line in _stdout/slurm-20260927_184804.out).
CHECK_REF_C12 = {"imagenet": 19.7, "acc_mean": 28.58,
                 "TIE": 5.681, "LCA": 3.005, "J": 0.650, "PH": 0.759, "RH": 0.753}
# Half a unit of the reference's printed precision, plus slack for a few fp32 (stored run, GPU)
# vs float64 (here, CPU) near-tie flips among 50k ImageNet images.
CHECK_TOL = {"imagenet": 0.1, "acc_mean": 0.01, "TIE": 0.002, "LCA": 0.002, "J": 0.001, "PH": 0.001, "RH": 0.001}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--config", required=True, help="Train config of the run (config.yaml or configs/fixed/<arm>.py).")
_AA("--checkpoint", required=True, help="Checkpoint (.pth).")
_AA("--arm", default=None, help="Arm name for the TSV. Default: the checkpoint's parent directory name.")
_AA("--modes", default="dist,ang,radial", help=f"Comma-separated subset of {','.join(MODES)}.")
_AA("--classifier", default="hyperbolic", choices=CLASSIFIERS,
    help="Class-embedding construction; see the module docstring.")
_AA("--out", default="output_validation/zeroshot_modes.tsv",
    help="Main TSV (appended). The u statistics go to <out stem>_ustats.tsv.")
_AA("--cls-config", default="configs/eval_zero_shot_classification.py")
_AA("--hier-config", default="configs/eval_hierarchical_metrics.py")
_AA("--chunk", type=int, default=S.CLS_CHUNK, help="Images per score-matrix chunk.")
_AA("--check", action="store_true",
    help="Run classifier=existing+ang (reproduces the stored numbers) and classifier=hyperbolic+dist, "
         f"print accuracies and hierarchical metrics, compare with the c12@20k reference. Writes nothing.")


def per_class_accuracy(preds, labels, num_classes: int) -> np.ndarray:
    return MulticlassAccuracy(num_classes, average="none")(preds, labels).numpy() * 100.0


# ---------------------------------------------------------------------- main
def append_tsv(path: str, rows: list[dict]) -> None:
    header = list(rows[0].keys())
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path) as f:
            old = f.readline().rstrip("\n").split("\t")
        if old != header:
            raise SystemExit(f"{path} has a different header -- refusing to append.\n  file: {old}\n  new : {header}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter="\t")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def print_rows(rows: list[dict]) -> None:
    print("\t".join(rows[0].keys()))
    for row in rows:
        print("\t".join(fmt(v) for v in row.values()))


def main(_A):
    if _A.check:
        runs = [("existing", "ang"), ("hyperbolic", "dist")]
    else:
        modes = [m.strip() for m in _A.modes.split(",") if m.strip()]
        for m in modes:
            if m not in MODES:
                parser.error(f"unknown mode {m!r}; choose from {MODES}")
        if _A.classifier == "existing" and set(modes) - {"ang"}:
            parser.error("--classifier existing gives unit-norm Euclidean class vectors: only --modes ang is meaningful")
        runs = [(_A.classifier, m) for m in modes]

    # The existing evaluators, instantiated from their own configs (datasets, prompts, data_dir, transform).
    cls_ev = instantiate(LazyConfig.load(_A.cls_config).evaluator)
    hier_ev = instantiate(LazyConfig.load(_A.hier_config).evaluator)
    hier_prompts = hier_ev._datasets_and_prompts["imagenet"]

    # Same model loading as scripts/evaluate.py.
    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    model = LazyFactory.build_model(LazyConfig.load(_A.config), device).eval()
    step = CheckpointManager(model=model).load(_A.checkpoint)
    if S.embedding_space(model) != "hyperbolic":
        raise SystemExit(f"{type(model).__name__} is Euclidean: use scripts/evaluate.py (mode ang = cosine).")
    kappa = S.curvature(model)
    arm = _A.arm or os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint)))
    print(f"[eval_zeroshot_modes] arm={arm} step={step} kappa={kappa:.6f} model={type(model).__module__}."
          f"{type(model).__name__} runs={runs}", flush=True)

    tokenizer = Tokenizer()
    hierarchy = ImageNetHierarchy()
    acc = {run: {} for run in runs}
    hier = {}
    ustat_rows = []

    for dname, prompts in cls_ev._datasets_and_prompts.items():
        class_names = CLASS_NAMES[dname]
        n_cls = DatasetCatalog.NUM_CLASSES[dname]
        image_feats, labels = cls_ev._encode_images(model, dname)

        classifiers = {k: S.class_embeddings(model, tokenizer, class_names, prompts, ENSEMBLE[k])
                       for k in {"hyperbolic"} | {k for k, _ in runs}}

        for run in runs:
            kind, mode = run
            preds = S.predict(image_feats, classifiers[kind], S.score_fn(mode, kappa), _A.chunk)
            acc[run][dname] = macro_accuracy(preds, labels, n_cls)
            if dname == "imagenet":
                if list(hier_prompts) != list(prompts):   # hierarchical eval uses its own prompts
                    hc = S.class_embeddings(model, tokenizer, class_names, hier_prompts, ENSEMBLE[kind])
                    preds = S.predict(image_feats, hc, S.score_fn(mode, kappa), _A.chunk)
                hier[run] = hierarchy.metrics(preds, labels)

        # u statistics of the (hyperbolic) class embeddings, and u vs per-class accuracy under dist.
        hyp = classifiers["hyperbolic"]
        u_cls = S.u_of(hyp, kappa).numpy()
        dist_preds = S.predict(image_feats, hyp, S.score_fn("dist", kappa), _A.chunk)
        pc_acc = per_class_accuracy(dist_preds, labels, n_cls)
        support = np.bincount(labels.numpy(), minlength=n_cls)[:len(u_cls)] > 0
        rho, p = spearmanr(u_cls[support], pc_acc[:len(u_cls)][support])
        ustat_rows.append({"arm": arm, "step": step, "classifier": "hyperbolic", "dataset": dname,
                           "n_classes": int(support.sum()),
                           "u_median": float(np.median(u_cls)), "u_p5": float(np.percentile(u_cls, 5)),
                           "u_p95": float(np.percentile(u_cls, 95)),
                           "spearman_u_vs_acc_dist": float(rho), "spearman_p": float(p)})
        print(f"[eval_zeroshot_modes] {dname}: " + "  ".join(
            f"{k}/{m}={acc[(k, m)][dname]:.2f}" for k, m in runs), flush=True)

    rows = []
    for run in runs:
        kind, mode = run
        row = {"arm": arm, "step": step, "mode": mode, "classifier": kind, **acc[run],
               "acc_mean": float(np.mean(list(acc[run].values())))}
        row.update(hier[run])
        rows.append(row)

    if _A.check:
        for row in rows:
            label = ("existing protocol reproduced (classifier=existing, ang == x~.class argmax)"
                     if row["classifier"] == "existing" else "Lorentz-distance protocol (classifier=hyperbolic, dist)")
            print(f"[check] {label}")
            print("        " + "  ".join(f"{k}={row[k]:.2f}" for k in cls_ev._datasets_and_prompts)
                  + f"  mean={row['acc_mean']:.3f}")
            print("        " + "  ".join(f"{k}={row[k]:.3f}" for k in HIER_KEYS))
            if row["classifier"] == "existing":
                bad = [k for k, ref in CHECK_REF_C12.items() if abs(row[k] - ref) > CHECK_TOL[k] + 1e-9]
                print("        diff vs ref: " + "  ".join(f"{k}={row[k] - ref:+.4f}" for k, ref in CHECK_REF_C12.items()))
                print(f"        vs c12@20k ref {CHECK_REF_C12} -> "
                      + ("PASS" if not bad else f"FAIL on {bad}")
                      + ("" if arm == "c12" else f"  (reference is for c12; this arm is {arm})"))
        print_rows(ustat_rows)
        return

    append_tsv(_A.out, rows)
    ustats_path = os.path.splitext(_A.out)[0] + "_ustats.tsv"
    append_tsv(ustats_path, ustat_rows)
    print_rows(rows)
    print()
    print_rows(ustat_rows)
    print(f"[eval_zeroshot_modes] appended {len(rows)} row(s) to {_A.out} and "
          f"{len(ustat_rows)} row(s) to {ustats_path}", flush=True)


if __name__ == "__main__":
    main(parser.parse_args())
