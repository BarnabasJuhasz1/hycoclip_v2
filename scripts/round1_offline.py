"""
Round-1 offline probes on trained checkpoints (no training). Each arm's model is loaded once.

  hyperlex      Step 8. Spearman rho between g(hypernym, hyponym) and the graded HyperLex score
                ("to what degree is WORD1 a type of WORD2": WORD1 = hyponym, WORD2 = hypernym),
                over all pairs and over nouns (POS == "N"). Each word is encoded alone, no prompt.
  hierarcaps    Step 8. HierarCaps test_expanded (paired positive / negative caption chains,
                general -> specific): AUC = P(mean g(positive) > mean g(negative)) over all
                (positive, negative) pairs (Mann-Whitney), mean g over the chain's links
                level k ⊒ level k+1. Text only. paired_acc = same comparison within each row.
                Same AUC / paired_acc for two one-factor chain scores (keys *_cos, *_du): mean
                cosine of consecutive items' spatial components (angle only), and mean
                u(level k+1) - u(level k) (radius only), u = losses.hier_radius. median_u_{pos,neg}
                = median u per level (index 0 = most general).
  crop_split    E2. grit_native_1k (shard 02050), drawn-box area ratio from the GRIT box
                coordinates (datasets/train/GRIT/box_area, scripts/build_grit_box_area.py) in
                buckets < 0.5, 0.5-0.9, >= 0.9, for cross_image (box_image -> full_image) and
                box_text_image (box_text -> box_image): N3 matched violation rate (Xi > omega,
                eta = 1), median g matched / shuffled, matched-vs-shuffled AUC with the same
                derangement as scripts/cone_margin_g.py. Read from cmp_ARM_n1000_<arm>_20k.npz.
  multi_parent  E3. grit_native_1k samples with >= 2 GRIT boxes. Parents = the crops (child = full
                image), and the box texts (child = caption):
                  * fraction of children inside all / some (>= 1, not all) / none of the parents' cones
                  * per parent pair (j, k): alpha = angle between their spatial components, and
                    whether alpha < omega_j + omega_k
                  * compromise: angle(child, normalised mean direction of its parents) vs the
                    smallest angle(child, parent j), both between spatial components

g(p, c) = 1 - Xi(p, c) / omega(p), omega at eta = 1 with the checkpoint's own theta_max (as in
scripts/cone_margin_g.py). All angles are computed on CPU in float64.

The drawn box of each probe sample comes from replaying grit_native's own pipeline (same TAR,
buffer_size=0, GroundedDatasetTarMapper(seed=0), same filter); the replay is checked against the
frozen manifest keys and against the npz's box_text token lengths.

    python scripts/round1_offline.py --arms c12 c12_hierchain --tasks hyperlex,hierarcaps,crop_split,multi_parent
    python scripts/round1_offline.py --arms c12 c12_hierchain --report
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.data.webdataset_mapper import GroundedDatasetTarMapper, ImageTextWebDataset
from hycoclip.probe_sets import _has_at_least_one_box
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone_margin_g import auc_greater, derangement  # noqa: E402
from geometry_report.violations import _load_pair  # noqa: E402

TASKS = ("hyperlex", "hierarcaps", "crop_split", "multi_parent")
BUCKETS = (("<0.5", 0.0, 0.5), ("0.5-0.9", 0.5, 0.9), (">=0.9", 0.9, math.inf))
E2_RELATIONS = ("cross_image", "box_text_image")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--arms", nargs="+", required=True)
_AA("--tasks", default=",".join(TASKS))
_AA("--step", type=int, default=20000)
_AA("--train-dir", default="/leonardo_scratch/fast/IscrC_TBSP/anja/output/training")
_AA("--out-dir", default="output_validation/round1")
_AA("--npz-dir", default="output_validation")
_AA("--probe-tar", default="datasets/train/GRIT/tar_fitted/02050.tar")
_AA("--manifest", default="probe_sets_frozen/grit_native_1k.json")
_AA("--box-area-dir", default="datasets/train/GRIT/box_area")
_AA("--hyperlex", default="/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/eval_step8/hyperlex/hyperlex-all.tsv")
_AA("--hierarcaps", default="/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/eval_step8/hierarcaps/hierarcaps_test_expanded.csv.gz")
_AA("--batch-size", type=int, default=256)
_AA("--report", action="store_true", help="Only collect the per-arm JSONs into TSV tables.")


# ----------------------------------------------------------------------------- geometry

class Geometry:
    """A checkpoint's encoders plus its curvature / aperture, everything returned in float64 on CPU."""

    def __init__(self, checkpoint: str, train_config: str, device):
        self.device = device
        cfg = LazyConfig.load(train_config)
        self.model = LazyFactory.build_model(cfg, device).eval()
        self.iteration = CheckpointManager(model=self.model).load(checkpoint, model_only=True)
        self.curv = self.model.curv.exp().detach().to("cpu", torch.float64)
        self.ap_cfg = self.model.entailment_cfg.aperture
        self.theta = losses.theta_max_at(self.iteration, int(cfg.train.num_iterations), self.ap_cfg)
        self.tokenizer = Tokenizer()

    @torch.no_grad()
    def texts(self, texts: list[str], batch_size: int) -> torch.Tensor:
        out = [self.model.encode_text(self.tokenizer(texts[i:i + batch_size]), project=True).double().cpu()
               for i in range(0, len(texts), batch_size)]
        return torch.cat(out)

    @torch.no_grad()
    def images(self, images: torch.Tensor, batch_size: int) -> torch.Tensor:
        out = [self.model.encode_image(images[i:i + batch_size].to(self.device).float().div(255), project=True)
               .double().cpu() for i in range(0, len(images), batch_size)]
        return torch.cat(out)

    def omega(self, p: torch.Tensor) -> torch.Tensor:
        return losses.aperture(p, self.curv, self.ap_cfg, self.theta)

    def g(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return 1.0 - L.oxy_angle(p, c, self.curv) / self.omega(p)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle between spatial components (rows of a and b), radians."""
    return torch.arccos((unit(a) * unit(b)).sum(-1).clamp(-1.0, 1.0))


# ----------------------------------------------------------------------------- probe replay

class _ReplayMapper(GroundedDatasetTarMapper):
    """grit_native's mapper draw (same seed, same RNG stream), plus every parent of the wanted keys."""

    def __init__(self, wanted: set[str]):
        super().__init__(seed=0)
        self.wanted = wanted

    def __call__(self, d: dict):
        sample, box_idx = self._sample(d)
        key, n = sample["__key__"], int(d["numparents.txt"])
        row = {"__key__": key, "box_idx": box_idx, "box_text": sample["box_text"], "text": sample["text"],
               "parent_texts": [d[f"parent{i:03d}.txt"] for i in range(n)]}
        if key in self.wanted and n >= 2:
            to_u8 = lambda t: (t * 255).round().to(torch.uint8)
            row["image"] = to_u8(sample["image"])
            row["parent_images"] = torch.stack([to_u8(self.image_transform(d[f"parent{i:03d}.jpg"])) for i in range(n)])
        return row


def probe_replay(_A) -> dict:
    """{key: row} for the grit_native_1k samples, cached in <out-dir>/probe_replay.pt."""
    cache = os.path.join(_A.out_dir, "probe_replay.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    with open(_A.manifest) as f:
        manifest = json.load(f)
    wanted = set(manifest["sample_keys"])
    dataset = ImageTextWebDataset(tarfiles=_A.probe_tar, mapper=_ReplayMapper(wanted), buffer_size=0,
                                  infinite_stream=False, seed=0, sample_filter=_has_at_least_one_box)
    rows = {}
    for row in dataset:
        if len(rows) == manifest["n_samples"]:
            break
        rows[row["__key__"]] = row
    if sorted(rows) != manifest["sample_keys"]:
        raise RuntimeError("replayed keys differ from the frozen grit_native_1k manifest")
    with open(os.path.join(_A.box_area_dir, os.path.basename(_A.probe_tar).replace(".tar", ".json"))) as f:
        areas = json.load(f)
    for key, row in rows.items():
        ratios = areas.get(key) or []
        r = ratios[row["box_idx"]] if row["box_idx"] < len(ratios) else None
        row["box_area_ratio"] = -1.0 if r is None else float(r)
    torch.save(rows, cache)
    return rows


# ----------------------------------------------------------------------------- tasks

def task_hyperlex(geo: Geometry, _A, rows) -> dict:
    df = pd.read_csv(_A.hyperlex, sep="\t")
    words = sorted(set(df.WORD1) | set(df.WORD2))
    emb = geo.texts(words, _A.batch_size)
    pos = {w: i for i, w in enumerate(words)}
    hyper = emb[[pos[w] for w in df.WORD2]]
    hypo = emb[[pos[w] for w in df.WORD1]]
    g = geo.g(hyper, hypo).numpy()
    nouns = (df.POS == "N").to_numpy()
    rho_all = spearmanr(g, df.AVG_SCORE).correlation
    rho_n = spearmanr(g[nouns], df.AVG_SCORE[nouns]).correlation
    return {"rho_all": float(rho_all), "rho_nouns": float(rho_n), "n_all": len(df), "n_nouns": int(nouns.sum()),
            "median_g_all": float(np.median(g))}


def task_hierarcaps(geo: Geometry, _A, rows) -> dict:
    df = pd.read_csv(_A.hierarcaps)
    chains = {col: [s.split(" => ") for s in df[col]] for col in ("positive", "negative")}
    texts = sorted({t for col in chains.values() for ch in col for t in ch})
    emb = geo.texts(texts, _A.batch_size)
    pos = {t: i for i, t in enumerate(texts)}
    u = losses.hier_radius(emb, geo.curv).numpy()

    def chain_scores(col):
        """Per chain, the mean over its links (parent = general ch[k], child = specific ch[k + 1]) of
        g (current), cos (angle only, spatial components) and du = u_child - u_parent (radius only)."""
        par, chi, owner = [], [], []
        for r, ch in enumerate(chains[col]):
            for k in range(len(ch) - 1):
                par.append(pos[ch[k]]); chi.append(pos[ch[k + 1]]); owner.append(r)
        link = {"g": geo.g(emb[par], emb[chi]).numpy(),
                "cos": (unit(emb[par]) * unit(emb[chi])).sum(-1).numpy(),
                "du": u[chi] - u[par]}
        owner = np.asarray(owner)
        n = np.bincount(owner, minlength=len(df))
        return {s: np.bincount(owner, weights=v, minlength=len(df)) / n for s, v in link.items()}

    sp, sn = chain_scores("positive"), chain_scores("negative")
    out = {"n_chains": len(df)}
    for s in ("g", "cos", "du"):
        sfx = "" if s == "g" else f"_{s}"   # the g keys keep their original names
        out[f"auc{sfx}"] = auc_greater(sp[s], sn[s])
        out[f"paired_acc{sfx}"] = float(np.mean(sp[s] > sn[s]))
        out[f"median_{s}_pos"], out[f"median_{s}_neg"] = float(np.median(sp[s])), float(np.median(sn[s]))
    for col, tag in (("positive", "pos"), ("negative", "neg")):
        depth = max(map(len, chains[col]))
        out[f"median_u_{tag}"] = [float(np.median(u[[pos[ch[k]] for ch in chains[col] if len(ch) > k]]))
                                  for k in range(depth)]
    return out


def task_crop_split(geo: Geometry | None, _A, rows, arm: str) -> dict:
    npz = np.load(os.path.join(_A.npz_dir, f"cmp_ARM_n1000_{arm}_{_A.step // 1000}k.npz"), allow_pickle=True)
    keys = [str(k) for k in npz["sample_key"]]
    if keys != sorted(rows):
        raise RuntimeError(f"{arm}: npz sample keys differ from the grit_native_1k replay")
    tok = Tokenizer()
    replay_len = np.array([min(len(tok([rows[k]["box_text"]])[0]), 77) for k in keys])
    if not np.array_equal(replay_len, np.asarray(npz["box_text/token_len"])):
        raise RuntimeError(f"{arm}: replayed drawn box texts do not match the npz's box_text token lengths")
    ratio = np.array([rows[k]["box_area_ratio"] for k in keys])
    perm = derangement(len(keys), 0)
    curv = torch.tensor(float(npz["curv"]), dtype=torch.float64)
    out = {"n_unknown_ratio": int((ratio < 0).sum()), "relations": {}}
    for name in E2_RELATIONS:
        _, _, p_sp, c_sp, p_aper, _ = _load_pair(npz, name)
        xi_m = L.oxy_angle(p_sp, c_sp, curv)
        g_m = (1.0 - xi_m / p_aper).numpy()
        g_s = (1.0 - L.oxy_angle(p_sp, c_sp[torch.as_tensor(perm)], curv) / p_aper).numpy()
        viol = (xi_m > p_aper).numpy()
        rel = {}
        for label, lo, hi in (("all", -math.inf, math.inf),) + BUCKETS:
            m = (ratio >= lo) & (ratio < hi) & (ratio >= 0 if label != "all" else True)
            rel[label] = {"n": int(m.sum()), "viol": float(viol[m].mean()), "median_g_m": float(np.median(g_m[m])),
                          "median_g_s": float(np.median(g_s[m])), "auc": auc_greater(g_m[m], g_s[m])}
        out["relations"][name] = rel
    return out


def _multi_parent_stats(geo: Geometry, children: list[torch.Tensor], parents: list[torch.Tensor]) -> dict:
    inside = {"all": 0, "some": 0, "none": 0}
    alpha, omega_sum, a_mean, a_min = [], [], [], []
    for x, P in zip(children, parents):
        om = geo.omega(P)
        ins = L.oxy_angle(P, x.expand_as(P), geo.curv) <= om
        inside["all" if ins.all() else "some" if ins.any() else "none"] += 1
        j, k = torch.triu_indices(len(P), len(P), offset=1)
        alpha.append(angle(P[j], P[k])); omega_sum.append(om[j] + om[k])
        a_mean.append(angle(x[None], unit(unit(P).mean(0, keepdim=True)))[0])
        a_min.append(angle(x.expand_as(P), P).min())
    alpha, omega_sum = torch.cat(alpha), torch.cat(omega_sum)
    a_mean, a_min = torch.stack(a_mean), torch.stack(a_min)
    deg = lambda t: float(torch.rad2deg(t.median()))
    n = len(children)
    return {"n_children": n, "n_parent_pairs": len(alpha),
            "frac_inside_all": inside["all"] / n, "frac_inside_some": inside["some"] / n,
            "frac_inside_none": inside["none"] / n,
            "median_alpha_deg": deg(alpha), "median_omega_sum_deg": deg(omega_sum),
            "frac_alpha_lt_omega_sum": float((alpha < omega_sum).double().mean()),
            "median_angle_to_mean_deg": deg(a_mean), "median_min_angle_deg": deg(a_min),
            "frac_mean_closer": float((a_mean < a_min).double().mean())}


def task_multi_parent(geo: Geometry, _A, rows) -> dict:
    multi = [rows[k] for k in sorted(rows) if len(rows[k]["parent_texts"]) >= 2]
    img = geo.images(torch.stack([r["image"] for r in multi]), _A.batch_size)
    crops = geo.images(torch.cat([r["parent_images"] for r in multi]), _A.batch_size)
    cap = geo.texts([r["text"] for r in multi], _A.batch_size)
    btx = geo.texts([t for r in multi for t in r["parent_texts"]], _A.batch_size)
    sizes = [len(r["parent_texts"]) for r in multi]
    return {"image_crops": _multi_parent_stats(geo, list(img), list(crops.split(sizes))),
            "caption_box_texts": _multi_parent_stats(geo, list(cap), list(btx.split(sizes)))}


# ----------------------------------------------------------------------------- report

def report(_A):
    def load(task, arm):
        path = os.path.join(_A.out_dir, f"{task}_{arm}.json")
        return json.load(open(path)) if os.path.exists(path) else None

    lines = {}
    rows = []
    for arm in _A.arms:
        hl, hc = load("hyperlex", arm), load("hierarcaps", arm)
        rows.append([arm] + ([f"{hl['rho_all']:.4f}", f"{hl['rho_nouns']:.4f}"] if hl else ["n/a"] * 2)
                    + ([f"{hc['auc']:.4f}", f"{hc['paired_acc']:.4f}"] if hc else ["n/a"] * 2)
                    + [f"{hc[k]:.4f}" if hc and k in hc else "n/a" for k in ("auc_cos", "auc_du")])
    lines["e1_step8"] = (["arm", "hyperlex_rho_all", "hyperlex_rho_nouns", "hierarcaps_auc", "hierarcaps_paired_acc",
                          "hierarcaps_auc_cos", "hierarcaps_auc_du"], rows)
    rows = []
    for arm in _A.arms:
        cs = load("crop_split", arm)
        if not cs:
            continue
        for rel, buckets in cs["relations"].items():
            for b, s in buckets.items():
                rows.append([arm, rel, b, str(s["n"]), f"{s['viol']:.4f}", f"{s['median_g_m']:+.4f}",
                             f"{s['median_g_s']:+.4f}", f"{s['auc']:.4f}"])
    lines["e2_crop_split"] = (["arm", "relation", "area_ratio", "n", "N3_viol_matched", "median_g_matched",
                               "median_g_shuffled", "AUC"], rows)
    rows, header = [], None
    for arm in _A.arms:
        mp = load("multi_parent", arm)
        if not mp:
            continue
        for kind, s in mp.items():
            header = ["arm", "parents"] + list(s)
            rows.append([arm, kind] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in s.values()])
    if header:
        lines["e3_multi_parent"] = (header, rows)
    for name, (header, rows) in lines.items():
        path = os.path.join(_A.out_dir, f"{name}.tsv")
        with open(path, "w") as f:
            f.write("\t".join(header) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
        print(f"== {path}")
        print("\t".join(header))
        for r in rows:
            print("\t".join(r))


def main(_A):
    os.makedirs(_A.out_dir, exist_ok=True)
    if _A.report:
        return report(_A)
    tasks = [t for t in _A.tasks.split(",") if t]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise SystemExit(f"unknown tasks {sorted(unknown)}")
    if "hyperlex" in tasks and not os.path.exists(_A.hyperlex):
        print(f"[skip] hyperlex: {_A.hyperlex} not found")
        tasks.remove("hyperlex")
    rows = probe_replay(_A) if {"crop_split", "multi_parent"} & set(tasks) else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for arm in _A.arms:
        geo = None
        for task in tasks:
            if task != "crop_split" and geo is None:
                ckpt = os.path.join(_A.train_dir, arm, f"checkpoint_{_A.step:08d}.pth")
                geo = Geometry(ckpt, f"configs/fixed/{arm}.py", device)
                print(f"[{arm}] iteration={geo.iteration} curv={float(geo.curv):.4f} "
                      f"theta_max={math.degrees(geo.theta):.2f} deg", flush=True)
            res = task_crop_split(geo, _A, rows, arm) if task == "crop_split" else globals()[f"task_{task}"](geo, _A, rows)
            with open(os.path.join(_A.out_dir, f"{task}_{arm}.json"), "w") as f:
                json.dump(res, f, indent=1)
            print(f"[{arm}] {task}: {json.dumps(res)[:400]}", flush=True)
        del geo
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(parser.parse_args())
