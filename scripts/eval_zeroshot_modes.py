"""
Zero-shot classification (all columns of configs/eval_zero_shot_classification.py)
plus the ImageNet hierarchical metrics (TIE, LCA, J, PH, RH of
configs/eval_hierarchical_metrics.py), with several scoring rules on the SAME
image and class embeddings.

    python scripts/eval_zeroshot_modes.py \
        --config <run>/config.yaml --checkpoint <run>/checkpoint_00020000.pth \
        --arm <name> --modes dist,ang,radial --out output_validation/zeroshot_modes.tsv

Reused, not reimplemented: model loading (as scripts/evaluate.py), the two
evaluators' own datasets / prompts / data_dir / image transform (instantiated
from their configs), image encoding (`classification._encode_dataset`,
project=True), class names (`CLASS_NAMES`), the tokenizer, the accuracy metric
(`MulticlassAccuracy(NUM_CLASSES[d])`, i.e. torchmetrics' macro / mean
per-class accuracy), and the hierarchical metrics
(`hierarchical_metrics.hierarchical_based_metrics` with the same synset order,
ancestor indices and WordNet graph).

IMPORTANT -- which class embeddings the existing eval actually used.
classification.py / hierarchical_metrics.py branch on
`isinstance(model, hycoclip.models.HyCoCLIP | MERU)`. Every run built from
`hycoclip.models2` FAILS that test (models2 defines its own class hierarchy), so
the existing eval took the CLIP branch for them:
    class = normalize(mean(normalize(encode_text(prompts, project=False))))
    score = x~ . class          (x~ = image spatial component, project=True)
Because |x~| is constant per image, argmax of that score == argmax of the
cosine: the stored numbers are effectively ANGLE-ONLY scores against a
unit-norm Euclidean prompt average. They are not Lorentz-distance numbers.

So this script has two class-embedding constructions, both taken verbatim from
the two branches of the existing code:
  --classifier hyperbolic (default): the existing HyCoCLIP/MERU branch --
      mean of encode_text(project=False) over prompts (tangent space, NOT
      normalized) -> * textual_alpha.exp() -> exp_map0 -- with
      losses.enforce_domain inserted before exp_map0 exactly where
      models2.encode_text applies it (no-op unless aperture mode == "domain"),
      so class embeddings live on the same manifold as the image embeddings.
      Valid for all modes.
  --classifier existing: the CLIP branch the existing eval ran for models2.
      Unit-norm Euclidean vectors, so only mode "ang" is meaningful (dist and
      radial would treat a unit vector as a hyperboloid point; refused).

Scores (S[image, class], prediction = argmax, ties -> lowest class index,
float64 on CPU; lorentz.py's @torch.autocast(device_type="cuda", dtype=float32)
would downcast float64 on GPU but leaves CPU ops alone):
  dist   : -d_L via lorentz.pairwise_dist(eps=1e-7)
  ang    : cosine of the spatial components
  radial : -|u(x) - u(c)|, u = asinh(sqrt(kappa) |x~|)  (diagnostic)

--check runs (a) classifier=existing + ang, which reproduces the stored
numbers (same argmax as the existing x~ . class score), compared against the
c12@20k reference, and (b) classifier=hyperbolic + dist, the Lorentz protocol.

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
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation import hierarchical_metrics as HM
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.class_names import CLASS_NAMES
from hycoclip.evaluation.classification import _encode_dataset
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

MODES = ("dist", "ang", "radial")
CLASSIFIERS = ("hyperbolic", "existing")
HIER_KEYS = ("TIE", "LCA", "J", "PH", "RH")

# c12 @ 20k, existing eval (eval_zero_shot_classification.json + hierarchical-metrics log line).
CHECK_REF_C12 = {"imagenet": 19.7, "acc_mean": 28.58,
                 "TIE": 5.618, "LCA": 3.005, "J": 0.650, "PH": 0.759, "RH": 0.753}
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
_AA("--chunk", type=int, default=4096, help="Images per score-matrix chunk.")
_AA("--check", action="store_true",
    help="Run classifier=existing+ang (reproduces the stored numbers) and classifier=hyperbolic+dist, "
         f"print accuracies and hierarchical metrics, compare with the c12@20k reference. Writes nothing.")


# ---------------------------------------------------------------- embeddings
def _enforce_domain(model, feats: torch.Tensor) -> torch.Tensor:
    cfg = getattr(model, "entailment_cfg", None)
    if cfg is None or "aperture" not in cfg:
        return feats
    return losses.enforce_domain(feats[None], model.curv.exp(), cfg.aperture)[0]


@torch.inference_mode()
def build_classifier(model, tokenizer, class_names, prompts, kind: str) -> torch.Tensor:
    """Prompt-averaged class embeddings, one of the two existing branches. Returns CPU float64."""
    all_class_feats = []
    for name in class_names:
        class_prompt_tokens = tokenizer([_pt.format(name) for _pt in prompts])
        class_feats = model.encode_text(class_prompt_tokens, project=False)
        if kind == "hyperbolic":
            # Existing HyCoCLIP/MERU branch: ensemble in the tangent space, then project.
            class_feats = class_feats.mean(dim=0)
            class_feats = class_feats * model.textual_alpha.exp()
            class_feats = _enforce_domain(model, class_feats)   # as models2.encode_text
            class_feats = L.exp_map0(class_feats, model.curv.exp())
        else:
            # Existing CLIP branch (what models2 runs actually got): normalize -> average -> normalize.
            class_feats = F.normalize(class_feats, dim=-1)
            class_feats = class_feats.mean(dim=0)
            class_feats = F.normalize(class_feats, dim=-1)
        all_class_feats.append(class_feats)
    return torch.stack(all_class_feats, dim=0).double().cpu()


def u_of(x: torch.Tensor, kappa: float) -> torch.Tensor:
    return torch.asinh(np.sqrt(kappa) * x.norm(dim=-1))


def score_fn(mode: str, kappa: float):
    kappa_t = torch.tensor(kappa, dtype=torch.float64)
    if mode == "dist":
        return lambda x, c: -L.pairwise_dist(x, c, kappa_t, eps=1e-7)
    if mode == "ang":
        def _ang(x, c):
            xn = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cn = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return xn @ cn.T
        return _ang
    if mode == "radial":
        return lambda x, c: -(u_of(x, kappa)[:, None] - u_of(c, kappa)[None, :]).abs()
    raise ValueError(mode)


def predict(image_feats: torch.Tensor, classifier: torch.Tensor, score, chunk: int) -> torch.Tensor:
    # torch.argmax returns the FIRST maximal index -> ties broken by class index.
    return torch.cat([score(_x, classifier).argmax(dim=-1) for _x in image_feats.split(chunk)])


# ------------------------------------------------------------------- metrics
def macro_accuracy(preds, labels, num_classes: int) -> float:
    return float(MulticlassAccuracy(num_classes)(preds, labels)) * 100.0


def per_class_accuracy(preds, labels, num_classes: int) -> np.ndarray:
    return MulticlassAccuracy(num_classes, average="none")(preds, labels).numpy() * 100.0


class Hierarchy:
    """The existing hierarchical-metrics inputs, loaded once."""

    def __init__(self):
        import pickle
        self.synset_order = pickle.load(open(HM.IMAGENET_SYNSET_ORDER, "rb"))
        self.ancestors = pickle.load(open(HM.ANCESTOR_INDICES, "rb"))
        self.graph = HM.create_nx_graph_from_edges(HM.IMAGENET_WORDNET_GRAPH)

    def metrics(self, preds: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
        # The existing eval sums these per 256-batch and divides by the total; one call is identical.
        tie, lca, jac, hp, hr, n = HM.hierarchical_based_metrics(
            preds, labels, self.ancestors, self.graph, self.synset_order)
        return dict(zip(HIER_KEYS, (tie / n, lca / n, jac / n, hp / n, hr / n)))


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
    kappa = float(model.curv.exp().item())
    arm = _A.arm or os.path.basename(os.path.dirname(os.path.abspath(_A.checkpoint)))
    print(f"[eval_zeroshot_modes] arm={arm} step={step} kappa={kappa:.6f} model={type(model).__module__}."
          f"{type(model).__name__} runs={runs}", flush=True)
    if type(model).__module__ != "hycoclip.models2":
        print("[eval_zeroshot_modes] NOTE: not a hycoclip.models2 model -- for this class the existing eval took "
              "the hyperbolic branch, so classifier=hyperbolic + dist is the existing protocol here.", flush=True)

    tokenizer = Tokenizer()
    hierarchy = Hierarchy()
    acc = {run: {} for run in runs}
    hier = {}
    ustat_rows = []

    for dname, prompts in cls_ev._datasets_and_prompts.items():
        class_names = CLASS_NAMES[dname]
        n_cls = DatasetCatalog.NUM_CLASSES[dname]
        loader = DataLoader(DatasetCatalog.build(dname, cls_ev._data_dir, "test", cls_ev._image_transform),
                            batch_size=64)
        image_feats, labels = _encode_dataset(loader, model, project=True)
        image_feats, labels = image_feats.double().cpu(), labels.cpu()

        classifiers = {k: build_classifier(model, tokenizer, class_names, prompts, k)
                       for k in {"hyperbolic"} | {k for k, _ in runs}}

        for run in runs:
            kind, mode = run
            preds = predict(image_feats, classifiers[kind], score_fn(mode, kappa), _A.chunk)
            acc[run][dname] = macro_accuracy(preds, labels, n_cls)
            if dname == "imagenet":
                if list(hier_prompts) != list(prompts):   # hierarchical eval uses its own prompts
                    hc = build_classifier(model, tokenizer, class_names, hier_prompts, kind)
                    preds = predict(image_feats, hc, score_fn(mode, kappa), _A.chunk)
                hier[run] = hierarchy.metrics(preds, labels)

        # u statistics of the (hyperbolic) class embeddings, and u vs per-class accuracy under dist.
        hyp = classifiers["hyperbolic"]
        u_cls = u_of(hyp, kappa).numpy()
        dist_preds = predict(image_feats, hyp, score_fn("dist", kappa), _A.chunk)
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
