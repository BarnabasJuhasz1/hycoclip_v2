"""
Round-2 offline evaluations of one checkpoint (no training), for hyperbolic models (MERU subclasses
of hycoclip.models / models2) and Euclidean CLIP models. Each task writes <out-dir>/<task>_<label>.json.

  hierarcaps_paper  HierarCaps 1K test set (data/hierarcaps_test.csv + assets/test_imgs) with the
                    protocol of Alper & Averbuch-Elor (ECCV 2024): a port of
                    code/evaluation/hierarchical_retrieval.py of github.com/TAU-VAILab/hierarcaps.
                    Radius r = distance to a root; `steps` (50) thresholds linspace(min r, max r) over
                    the 4000 test captions; per unique image, at each threshold the best-scoring
                    caption among those with r <= threshold, appended when it differs from the last;
                    precision = |pred & gt| / |pred| (gt = every caption of the image's reference
                    chains), recall = mean over levels k = 1..4 of [some reference chain's level-k
                    caption is predicted], d_corr = mean over chains of Kendall tau(argsort r, [1..4]).
                    CLIP: score = cosine, root = normalised embedding of "", r = |e - root| (the
                    paper's setting). Hyperbolic: score = -d_L and two roots, "origin"
                    (r = d_L(O, x)) and "empty" (r = d_L(e(""), x)).
  hierarcaps_split  test_expanded positive vs negative chains, as round1_offline task_hierarcaps:
                    AUC / paired_acc of the chain-mean link score over links (ch[k], ch[k + 1]):
                    g = 1 - Xi(parent, child) / omega(parent) (hyperbolic), cos (angle only, all
                    models), du = r(child) - r(parent) (radius only; r = losses.hier_radius for
                    hyperbolic models, |e - e("")| on normalised embeddings for CLIP).
  hyperlex          Spearman rho with the HyperLex AVG_SCORE ("to what degree is WORD1 a type of
                    WORD2"), all pairs and nouns, readouts g(WORD2, WORD1) (hyperbolic) and cosine
                    (all models). Each word encoded alone, no prompt (as round1_offline).
  coarse_cls        Coarse-label zero-shot classification, accuracy in % (macro, = micro here: the
                    sets are balanced), scored as the fixed evaluator does (scoring.py: dist for
                    hyperbolic models, cosine for CLIP), prompt templates of the dataset in
                    configs/eval_zero_shot_classification.py:
                      direct       classify among the coarse class names
                      fine2coarse  classify among the set's fine classes, map to their coarse label
                    cifar100_coarse  CIFAR-100 test, 20 superclasses (TFDS coarse_label; names in
                                     CIFAR100_COARSE_NAMES)
                    breeds_entity13 / breeds_entity30  ImageNet val restricted to the BREEDS classes
                                     (scripts/build_breeds_sets.py), name = first WordNet synonym

omega = losses.aperture at the checkpoint's own theta_max in domain mode (as round1_offline); in
meru mode the raw half-aperture (multiplier 1). rho and AUC are invariant to that multiplier.

    python scripts/round2_evals.py --label c12 --checkpoint <ckpt> --train-config configs/fixed/c12.py
    python scripts/round2_evals.py --list _jobs/round2_evals.list --index 3      (one line of the list)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.stats import kendalltau, spearmanr
from torch.utils.data import DataLoader, Dataset, Subset

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.class_names import CLASS_NAMES
from hycoclip.evaluation.classification import macro_accuracy
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone_margin_g import auc_greater  # noqa: E402

TASKS = ("hierarcaps_paper", "hierarcaps_split", "hyperlex", "coarse_cls")
# TFDS cifar100 coarse_label names -> prompt names; "vehicles_1" / "vehicles_2" have no semantic
# names in CIFAR-100 (bicycle, bus, motorcycle, pickup truck, train / lawn-mower, rocket,
# streetcar, tank, tractor).
CIFAR100_COARSE_NAMES = {"medium_mammals": "medium-sized mammals", "vehicles_1": "vehicles",
                         "vehicles_2": "other vehicles"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--label")
_AA("--checkpoint")
_AA("--train-config")
_AA("--list", help="File of 'label checkpoint train_config' lines (# comments); run line --index.")
_AA("--index", type=int, default=None, help="Line of --list (default: $SLURM_ARRAY_TASK_ID).")
_AA("--tasks", default=",".join(TASKS))
_AA("--out-dir", default="output_validation/round2")
_AA("--data-dir", default="datasets/eval")
_AA("--hierarcaps-repo", default="/leonardo_scratch/large/userexternal/astanic0/anja/datasets/hierarcaps_repo")
_AA("--hierarcaps-expanded", default="/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/eval_step8/hierarcaps/hierarcaps_test_expanded.csv.gz")
_AA("--hyperlex", default="/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/eval_step8/hyperlex/hyperlex-all.tsv")
_AA("--breeds-dir", default="/leonardo_scratch/large/userexternal/astanic0/anja/datasets/breeds")
_AA("--steps", type=int, default=50, help="HierarCaps radius thresholds (the paper's default).")
_AA("--batch-size", type=int, default=256)
_AA("--num-workers", type=int, default=8)

IMAGE_TRANSFORM = T.Compose([T.Resize(224, T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor()])


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class Model:
    """A checkpoint's encoders, scoring rule and (hyperbolic) cone geometry; float64 on CPU."""

    def __init__(self, checkpoint: str, train_config: str, device):
        cfg = LazyConfig.load(train_config)
        self.model = LazyFactory.build_model(cfg, device).eval()
        self.iteration = CheckpointManager(model=self.model).load(checkpoint, model_only=True)
        self.device = device
        self.space = S.embedding_space(self.model)
        self.hyp = self.space == "hyperbolic"
        self.kappa = S.curvature(self.model)
        self.mode = S.DEFAULT_MODES[self.space][0]
        self.score = S.score_fn(self.mode, self.kappa)
        self.tokenizer = Tokenizer()
        if self.hyp:
            self.curv = self.model.curv.exp().detach().to("cpu", torch.float64)
            self.ap_cfg = self.model.entailment_cfg.aperture
            self.theta = (losses.theta_max_at(self.iteration, int(cfg.train.num_iterations), self.ap_cfg)
                          if self.ap_cfg.mode == "domain" else 1.0)

    @torch.inference_mode()
    def texts(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        return torch.cat([self.model.encode_text(self.tokenizer(texts[i:i + batch_size]), project=True).double().cpu()
                          for i in range(0, len(texts), batch_size)])

    @torch.inference_mode()
    def images(self, loader) -> tuple[torch.Tensor, torch.Tensor]:
        feats, labels = [], []
        for x, y in loader:
            feats.append(self.model.encode_image(x.to(self.device), project=True).double().cpu())
            labels.append(torch.as_tensor(y))
        return torch.cat(feats), torch.cat(labels)

    @torch.inference_mode()
    def classifier(self, names: list[str], prompts: list[str]) -> torch.Tensor:
        return S.class_embeddings(self.model, self.tokenizer, names, prompts)

    def omega(self, p: torch.Tensor) -> torch.Tensor:
        return losses.aperture(p, self.curv, self.ap_cfg, self.theta)

    def g(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return 1.0 - L.oxy_angle(p, c, self.curv) / self.omega(p)

    def d_origin(self, x: torch.Tensor) -> torch.Tensor:
        return torch.asinh(self.curv.sqrt() * x.norm(dim=-1)) / self.curv.sqrt()


class Images(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform   # (path or HWC uint8 array, label)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, y = self.items[i]
        img = Image.open(src).convert("RGB") if isinstance(src, str) else Image.fromarray(src)
        return self.transform(img), y


def _loader(dataset, _A):
    return DataLoader(dataset, batch_size=_A.batch_size, num_workers=_A.num_workers)


# ----------------------------------------------------------------------------- tasks

def task_hierarcaps_paper(m: Model, _A) -> dict:
    df = pd.read_csv(os.path.join(_A.hierarcaps_repo, "data", "hierarcaps_test.csv"))
    img_dir = os.path.join(_A.hierarcaps_repo, "assets", "test_imgs")
    id2fn = {int(os.path.splitext(f)[0].split("_")[-1]): os.path.join(img_dir, f) for f in os.listdir(img_dir)}
    df["image_id"] = df.image_url.str.extract(r"_(\d+)")[0].astype(int)
    assert df.image_id.isin(id2fn).all(), "COCO image ID(s) missing image files"
    df["img_fn"] = df.image_id.map(id2fn)
    texts = np.array([[x.strip() for x in c.split("=>")] for c in df.captions])
    assert texts.shape[1] == 4, "every HierarCaps test chain has 4 captions"
    n = len(df)

    emb = m.texts(list(texts.reshape(-1)), _A.batch_size)                       # (4n, D)
    uniq = df.img_fn.drop_duplicates().tolist()
    img_idx = {fn: i for i, fn in enumerate(uniq)}
    vis, _ = m.images(_loader(Images([(fn, 0) for fn in uniq], IMAGE_TRANSFORM), _A))
    v2t = defaultdict(list)
    for i, fn in enumerate(df.img_fn):
        v2t[img_idx[fn]].append(i)
    scores = m.score(vis, emb).numpy().reshape(len(uniq), n, 4)              # image x caption

    root = m.texts([""])[0]
    if m.hyp:
        radii = {"origin": m.d_origin(emb).numpy().reshape(n, 4),
                 "empty": (-m.score(root[None], emb))[0].numpy().reshape(n, 4)}
    else:
        radii = {"empty": (unit(emb) - unit(root)).norm(dim=-1).numpy().reshape(n, 4)}

    out = {"n_chains": n, "n_images": len(uniq), "steps": _A.steps, "score": m.mode}
    for name, rad in radii.items():
        levels = np.linspace(rad.min(), rad.max(), _A.steps)
        masks = [rad <= t for t in levels]
        texts_m = [texts[mk] for mk in masks]
        precisions, recalls, lengths = [], [], []
        for j in range(len(uniq)):
            s = scores[j]
            preds = []
            for mk, tm in zip(masks, texts_m):
                t = tm[s[mk].argmax()]
                if not preds or preds[-1] != t:
                    preds.append(t)
            gts = [texts[i] for i in v2t[j]]
            s_preds, s_gts = set(preds), {t for x in gts for t in x}
            tp, fp = len(s_preds & s_gts), len(s_preds - s_gts)
            precisions.append(tp / max(1, tp + fp))
            recalls.append(sum(any(x[k] in s_preds for x in gts) for k in range(4)) / 4.0)
            lengths.append(len(preds))
        ranks = np.argsort(rad, axis=1)
        d_corr = float(np.mean([kendalltau(r, [1, 2, 3, 4]).correlation for r in ranks]))
        out[name] = {"precision": float(np.mean(precisions)), "recall": float(np.mean(recalls)),
                     "d_corr": d_corr, "mean_pred_len": float(np.mean(lengths))}
    return out


def task_hierarcaps_split(m: Model, _A) -> dict:
    df = pd.read_csv(_A.hierarcaps_expanded)
    chains = {col: [s.split(" => ") for s in df[col]] for col in ("positive", "negative")}
    texts = sorted({t for col in chains.values() for ch in col for t in ch})
    emb = m.texts(texts, _A.batch_size)
    pos = {t: i for i, t in enumerate(texts)}
    if m.hyp:
        r = losses.hier_radius(emb, m.curv).numpy()
    else:
        r = (unit(emb) - unit(m.texts([""])[0])).norm(dim=-1).numpy()

    def chain_scores(col):
        par, chi, owner = [], [], []
        for k_row, ch in enumerate(chains[col]):
            for k in range(len(ch) - 1):
                par.append(pos[ch[k]]); chi.append(pos[ch[k + 1]]); owner.append(k_row)
        link = {"cos": (unit(emb[par]) * unit(emb[chi])).sum(-1).numpy(), "du": r[chi] - r[par]}
        if m.hyp:
            link["g"] = m.g(emb[par], emb[chi]).numpy()
        owner = np.asarray(owner)
        cnt = np.bincount(owner, minlength=len(df))
        return {s: np.bincount(owner, weights=v, minlength=len(df)) / cnt for s, v in link.items()}

    sp, sn = chain_scores("positive"), chain_scores("negative")
    out = {"n_chains": len(df), "radius": "hier_radius" if m.hyp else "|e - e('')|"}
    for s in sp:
        out[f"auc_{s}"] = auc_greater(sp[s], sn[s])
        out[f"paired_acc_{s}"] = float(np.mean(sp[s] > sn[s]))
    return out


def task_hyperlex(m: Model, _A) -> dict:
    df = pd.read_csv(_A.hyperlex, sep="\t")
    words = sorted(set(df.WORD1) | set(df.WORD2))
    emb = m.texts(words, _A.batch_size)
    pos = {w: i for i, w in enumerate(words)}
    hyper, hypo = emb[[pos[w] for w in df.WORD2]], emb[[pos[w] for w in df.WORD1]]
    readouts = {"cos": (unit(hyper) * unit(hypo)).sum(-1).numpy()}
    if m.hyp:
        readouts["g"] = m.g(hyper, hypo).numpy()
    nouns = (df.POS == "N").to_numpy()
    out = {"n_all": len(df), "n_nouns": int(nouns.sum())}
    for name, v in readouts.items():
        out[f"rho_all_{name}"] = float(spearmanr(v, df.AVG_SCORE).correlation)
        out[f"rho_nouns_{name}"] = float(spearmanr(v[nouns], df.AVG_SCORE[nouns]).correlation)
    return out


def task_coarse_cls(m: Model, _A) -> dict:
    prompts = LazyConfig.load("configs/eval_zero_shot_classification.py").evaluator.datasets_and_prompts
    out = {"score": m.mode}

    # CIFAR-100, 20 superclasses
    import tensorflow_datasets as tfds   # lazy, as hycoclip.data.evaluation.TfdsWrapper
    ds, info = tfds.load("cifar100", split="test", data_dir=str(_A.data_dir), with_info=True)
    rows = list(tfds.as_numpy(ds))
    coarse_names = [CIFAR100_COARSE_NAMES.get(n, n.replace("_", " ")) for n in info.features["coarse_label"].names]
    f2c = {}
    for r in rows:
        assert f2c.setdefault(int(r["label"]), int(r["coarse_label"])) == int(r["coarse_label"])
    feats, fine = m.images(_loader(Images([(r["image"], int(r["label"])) for r in rows], IMAGE_TRANSFORM), _A))
    coarse = torch.tensor([f2c[int(y)] for y in fine])
    cp = list(prompts["cifar100"])
    pred_c = S.predict(feats, m.classifier(coarse_names, cp), m.score)
    pred_f = S.predict(feats, m.classifier(list(CLASS_NAMES["cifar100"]), cp), m.score)
    out["cifar100_coarse"] = {
        "direct": macro_accuracy(pred_c, coarse, 20),
        "fine2coarse": macro_accuracy(torch.tensor([f2c[int(p)] for p in pred_f]), coarse, 20),
        "fine": macro_accuracy(pred_f, fine, 100), "n": len(rows), "coarse_names": coarse_names}

    # BREEDS on ImageNet val
    sets = {k: json.load(open(os.path.join(_A.breeds_dir, f"{k}.json"))) for k in ("entity13", "entity30")}
    inet = DatasetCatalog.build("imagenet", _A.data_dir, "test", IMAGE_TRANSFORM)
    assert list(inet.classes) == sets["entity13"]["imagenet_wnids"], "ImageNet folder order != BREEDS class ids"
    wanted = {c for s in sets.values() for sub in s["subclasses"] for c in sub}
    idx = [i for i, y in enumerate(inet.targets) if y in wanted]
    feats, labels = m.images(_loader(Subset(inet, idx), _A))
    ip = list(prompts["imagenet"])
    for k, s in sets.items():
        c_of = {c: si for si, sub in enumerate(s["subclasses"]) for c in sub}
        keep = torch.tensor([int(y) in c_of for y in labels])
        f, y = feats[keep], labels[keep]
        yc = torch.tensor([c_of[int(v)] for v in y])
        names = [n.split(",")[0].strip() for n in s["superclass_names"]]
        flat = [c for sub in s["subclasses"] for c in sub]
        pred_c = S.predict(f, m.classifier(names, ip), m.score)
        pred_f = S.predict(f, m.classifier([CLASS_NAMES["imagenet"][c] for c in flat], ip), m.score)
        out[f"breeds_{k}"] = {
            "direct": macro_accuracy(pred_c, yc, len(names)),
            "fine2coarse": macro_accuracy(torch.tensor([c_of[flat[int(p)]] for p in pred_f]), yc, len(names)),
            "n": int(keep.sum()), "superclass_names": names}
    return out


# ----------------------------------------------------------------------------- main

def main(_A):
    if _A.list:
        i = _A.index if _A.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        lines = [ln.split() for ln in open(_A.list) if ln.strip() and not ln.startswith("#")]
        _A.label, _A.checkpoint, _A.train_config = lines[i][:3]
    tasks = [t for t in _A.tasks.split(",") if t]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise SystemExit(f"unknown tasks {sorted(unknown)}")
    os.makedirs(_A.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = Model(_A.checkpoint, _A.train_config, device)
    meta = {"label": _A.label, "checkpoint": os.path.realpath(_A.checkpoint), "train_config": _A.train_config,
            "iteration": m.iteration, "space": m.space, "kappa": m.kappa, "score": m.mode}
    print(f"[{_A.label}] {json.dumps(meta)}", flush=True)
    for task in tasks:
        res = {"meta": meta, **globals()[f"task_{task}"](m, _A)}
        with open(os.path.join(_A.out_dir, f"{task}_{_A.label}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{_A.label}] {task}: {json.dumps({k: v for k, v in res.items() if k != 'meta'})[:600]}", flush=True)


if __name__ == "__main__":
    main(parser.parse_args())
