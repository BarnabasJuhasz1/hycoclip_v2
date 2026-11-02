"""
Offline loss and force analysis on trained checkpoints (no training).

Every saved checkpoint of each arm (checkpoint_<step>.pth) is evaluated on the same 8 fixed batches of
192: 4 consecutive batches from each of shards 02049 and 02050 (buffer_size=0), drawn by the arm's own
config mapper with its config seed, after torch.manual_seed(seed) for RandomResizedCrop. So every
checkpoint, and every arm, sees the same samples, boxes and crops (sample_sha1 in each JSON). One GPU,
float32, eval mode, world_size 1: the contrastive and batch-negative pools are the local 192 (training
all-gathers 768). The checkpoint's step sets the annealed theta_max and lambda_neg(t).

Terms and their weights in the total loss:
  L_con                 1
  L_pos:<pair> (4)      0.5 * entail_weight      parent ⊒ child: text_image (T ⊒ I), box_text_image
                                                 (Tbox ⊒ Ibox), cross_image (Ibox ⊒ I), cross_text (Tbox ⊒ T)
  L_neg:<pair>          lambda_neg(t)            the pairs whose gamma is not None
  L_chain, L_rad        hier.lambda_chain, hier.lambda_rad      (HyCoCLIPHierChain arms)
  L_floor               hier.box_text_floor_lambda              (box_text_floor_delta > 0)
sum_T w_T T is checked against model.forward's own loss on every batch.

Per term T, w_T included everywhere except `value` and `active`:
  value, active     T, mean over the batches; fraction of active hinges pooled over the batches
                    (L_neg: off-diagonal candidates with slack < gamma, as hycoclip.diagnostics; L_con: none)
  force_<e>         mean over the instances of entity e of w_T dT/du(x_e), u = asinh(sqrt(k) ||x_e||),
                    from the gradient w.r.t. the space components x_e:
                    dT/du = <grad_x T, x / ||x||> cosh(u) / sqrt(k).
                    Positive = descent moves e TOWARD the origin. e in image, box_image, caption,
                    box_text, H1..H4 (H_k: chain level k of each annotated row).
  dTds              d(w_T T)/ds at s = 1, with every pre-domain tangent vector scaled by s
                    (u = sqrt(k) s alpha ||raw|| + rho_min), through the training graph.
                    Positive = the term's loss DECREASES when everything moves toward the origin.
                    dTds_shrink / dTds_grow = one-sided finite differences of the value,
                    (T(1) - T(1 - eps)) / eps and (T(1 + eps) - T(1)) / eps. They differ from dTds through
                    detached quantities (L_neg's omega under detach_aperture), and from each other when
                    many hinges sit within ~eps (u - rho_min) of their kink.
  gnorm_text/image  ||gradient of the 8-batch mean of w_T T|| w.r.t. the text encoder (textual,
                    textual_proj, textual_alpha) / the image encoder (visual, visual_proj, visual_alpha).
  cos_text          cosine between those text-encoder gradients, for every pair of terms.

The gradients w.r.t. the encoder outputs come from one loss-only graph per batch. The parameter
gradients are then vector-Jacobian products through the encoders, re-run in chunks, one backward per term.

    python scripts/loss_forces.py --arms c12 c12_hierchain c12_hierchain_floor
    python scripts/loss_forces.py --arms c12 c12_hierchain c12_hierchain_floor --report
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re

import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.data.webdataset_mapper import HIER_NUM_LEVELS, ImageTextWebDataset, hier_chain_model_inputs
from hycoclip.models2 import HyCoCLIPHierChain
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

POS_PAIRS = {  # pair: (parent, child), the argument order of losses.entailment_loss
    "text_image": ("caption", "image"), "box_text_image": ("box_text", "box_image"),
    "cross_image": ("box_image", "image"), "cross_text": ("box_text", "caption"),
}
BASE_ENTITIES = ("image", "box_image", "caption", "box_text")
ENTITIES = BASE_ENTITIES + tuple(f"H{k + 1}" for k in range(HIER_NUM_LEVELS))
TERM_ORDER = (["L_con"] + [f"L_pos:{p}" for p in POS_PAIRS] + [f"L_neg:{p}" for p in POS_PAIRS]
              + ["L_chain", "L_rad", "L_floor"])
# Plot colours follow the arm (palette slots 1-8 in this order), whichever arms a report includes.
ARM_ORDER = ("c12", "c12_hierchain", "c12_hierchain_floor", "c12_floor_fullcrop", "c12_floor_theta90",
             "c12_floor_learncurv", "c12_floor_angcon")
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--arms", nargs="+", required=True)
_AA("--steps", nargs="*", type=int, default=None, help="Default: every checkpoint_<8 digits>.pth of the arm.")
_AA("--train-dir", default="/leonardo_scratch/fast/IscrC_TBSP/anja/output/training")
_AA("--tar-dir", default="datasets/train/GRIT/tar_fitted")
_AA("--shards", nargs="+", default=["02049", "02050"])
_AA("--batches-per-shard", type=int, default=4)
_AA("--batch-size", type=int, default=192)
_AA("--seed", type=int, default=0)
_AA("--chunk", type=int, default=96, help="Encoder re-run chunk size for the parameter VJPs.")
_AA("--fd-eps", type=float, default=5e-3)
_AA("--json-dir", default="output_validation/loss_forces")
_AA("--tsv", default="output_validation/loss_forces.tsv")
_AA("--overwrite", action="store_true", help="Recompute checkpoints that already have a JSON.")
_AA("--report", action="store_true", help="Only collect the per-checkpoint JSONs into TSVs and plots.")


# ----------------------------------------------------------------------------- data

def fixed_batches(cfg, _A) -> list[dict]:
    """The arm's own mapper over each shard in order (buffer_size=0): its first batches_per_shard batches."""
    batches = []
    for shard in _A.shards:
        torch.manual_seed(_A.seed)                 # RandomResizedCrop draws from torch's global RNG
        mapper = instantiate(cfg.dataset.mapper)   # fresh, so its box RNG restarts at the config seed
        dataset = ImageTextWebDataset(tarfiles=os.path.join(_A.tar_dir, f"{shard}.tar"), mapper=mapper,
                                      buffer_size=0, infinite_stream=False, seed=_A.seed)
        loader = iter(DataLoader(dataset, batch_size=_A.batch_size, num_workers=0,
                                 collate_fn=LazyFactory.safe_collate))
        batches += [next(loader) for _ in range(_A.batches_per_shard)]
    return batches


def sample_sha1(batches: list[dict]) -> str:
    h = hashlib.sha1()
    for b in batches:
        h.update("\n".join(f"{k}\t{t}" for k, t in zip(b["__key__"], b["box_text"])).encode())
        h.update(b["image"].numpy().tobytes())
        h.update(b["box_image"].numpy().tobytes())
    return h.hexdigest()


def model_inputs(batch: dict, tokenizer, device) -> tuple[list, dict]:
    """Positional args and kwargs of model.forward, built as scripts/train.py builds them."""
    args = [batch["image"].to(device), batch["box_image"].to(device),
            tokenizer(batch["text"]), tokenizer(batch["box_text"])]
    kw = {}
    if "hier_mask" in batch:
        kw = hier_chain_model_inputs(batch, tokenizer)
        if "box_area_ratio" in batch:
            kw["box_area_ratio"] = batch["box_area_ratio"]
        for k in ("hier_index", "hier_rows", "hier_scores", "hier_pair_mask", "box_area_ratio"):
            if k in kw:
                kw[k] = kw[k].to(device)
    return args, kw


# ----------------------------------------------------------------------------- loss decomposition

def embed(model, raw: dict, s, kw: dict) -> dict:
    """MERU.encode_*'s projection of the raw encoder outputs, every pre-domain tangent vector scaled by s.
    "H" is (n_ann, 4, D): the chain levels H1..H4 of each annotated row, as HyCoCLIPHierChain gathers them."""
    curv = model.curv.exp()

    def lift(x, alpha):
        x = losses.enforce_domain(x * alpha.exp() * s, curv, model.entailment_cfg.aperture)
        return L.exp_map0(x, curv)

    E = {e: lift(raw[e], model.visual_alpha if "image" in e else model.textual_alpha) for e in BASE_ENTITIES}
    if "hier" in raw:
        E["H"] = lift(raw["hier"], model.textual_alpha)[kw["hier_index"]]
    return E


def loss_terms(model, E: dict, kw: dict, step: int, total: int) -> tuple[dict, dict]:
    """({term: (weight, value)}, {term: (n_active, n)}) for the embeddings E, as model.forward combines them."""
    cfg, curv, scale = model.entailment_cfg, model.curv.exp(), model.logit_scale.exp()
    ap, theta = cfg.aperture, losses.theta_max_at(step, total, cfg.aperture)
    batch_neg = cfg.negatives.mode == "batch"
    extra = {"box_area_ratio": kw["box_area_ratio"]} if "box_area_ratio" in kw else {}
    out = model.loss_fn(E["image"], E["caption"], E["box_image"], E["box_text"], E["image"], E["caption"],
                        curv, 0, scale, entail_weight=model.entail_weight, step=step, total_steps=total,
                        all_box_image_feats=E["box_image"] if batch_neg else None,
                        all_box_text_feats=E["box_text"] if batch_neg else None, **extra)["logging"]
    terms = {"L_con": (1.0, out["contrastive_loss"])}
    active = {}
    with torch.no_grad():
        thr = cfg.get("full_crop_threshold", None)
        for pair, (p, c) in POS_PAIRS.items():
            terms[f"L_pos:{pair}"] = (0.5 * model.entail_weight, out[f"{pair}_entailment_loss"])
            hit = L.oxy_angle(E[p], E[c], curv) > losses.aperture(E[p], curv, ap, theta)
            if pair == "cross_image" and thr is not None:
                hit &= kw["box_area_ratio"] < thr
            active[f"L_pos:{pair}"] = (int(hit.sum()), hit.numel())
        for pair, (p, c) in POS_PAIRS.items():
            gamma = losses.resolve_pair_gamma(cfg.negatives, pair) if batch_neg else None
            if gamma is None:
                continue
            terms[f"L_neg:{pair}"] = (out["lambda_neg"], out[f"{pair}_neg_loss"])
            slack = losses.negative_slack("batch", E[p], E[c], curv, ap, theta)
            off = ~torch.eye(len(slack), dtype=torch.bool, device=slack.device)
            active[f"L_neg:{pair}"] = (int((slack[off] < gamma).sum()), int(off.sum()))
    if isinstance(model, HyCoCLIPHierChain):
        hc = model.hier_cfg
        if hc.d2_weight > 0 or hc.top_floor_delta > 0:
            raise NotImplementedError("hier.d2_weight / hier.top_floor_delta terms are not split out here")
        if hc.box_text_floor_delta > 0:
            terms["L_floor"] = (hc.box_text_floor_lambda, losses.box_text_floor_loss(E["box_text"], curv, hc, ap))
            with torch.no_grad():
                low = losses.hier_radius(E["box_text"], curv) < ap.rho_min + hc.box_text_floor_delta
            active["L_floor"] = (int(low.sum()), low.numel())
        zero = E["box_text"].new_zeros(())
        L_chain = L_rad = zero
        n_act = {"hinge": (0, 0), "margin": (0, 0)}
        if "H" in E:
            rows = kw["hier_rows"]
            chain = torch.cat([E["box_text"][rows].unsqueeze(1), E["H"]], dim=1)
            caption = E["caption"][rows] if hc.caption_link else None
            ht = losses.hier_chain_terms(chain, kw["hier_scores"], kw["hier_pair_mask"], curv, theta, hc, ap, caption)
            red = losses.reduce_hier_chain_terms(ht, hc)
            L_chain, L_rad = red["L_chain"], red["L_rad"]
            for key in n_act:
                v = torch.cat([ht[key]] + ([ht[f"cap_{key}"]] if ht["cap_hinge"] is not None else [])).detach()
                n_act[key] = (int((v > 0).sum()), v.numel())
        terms["L_chain"], terms["L_rad"] = (hc.lambda_chain, L_chain), (hc.lambda_rad, L_rad)
        active["L_chain"], active["L_rad"] = n_act["hinge"], n_act["margin"]
    return terms, active


def radial_derivative(grad: torch.Tensor, x: torch.Tensor, curv) -> torch.Tensor:
    """dT/du per point from dT/dx, u = asinh(sqrt(k) ||x||) along x's own direction."""
    grad, x, rc = grad.double(), x.double(), curv.double().sqrt()
    nx = x.norm(dim=-1)
    return (grad * x).sum(-1) / nx * torch.cosh(torch.asinh(rc * nx)) / rc


def encoder_params(model) -> dict:
    """{"text" | "image": (encoder + projection params, alpha)}: the gradient vector of each group."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return {"text": ([p for n, p in named if n.startswith(("textual.", "textual_proj."))], model.textual_alpha),
            "image": ([p for n, p in named if n.startswith(("visual.", "visual_proj."))], model.visual_alpha)}


# ----------------------------------------------------------------------------- one checkpoint

def analyse_checkpoint(model, batches: list[dict], step: int, total: int, _A) -> dict:
    device = model.device
    tokenizer = Tokenizer()
    groups = encoder_params(model)
    curv = model.curv.exp().detach()
    rho_min = model.entailment_cfg.aperture.rho_min

    names = None
    acc = {}                                       # per-term sums over the batches
    flat = {}                                      # {"text" | "image": (n_terms, P) summed parameter gradients}
    checks = {"max_rel_err_total": 0.0, "max_rel_err_ds_identity": 0.0, "max_abs_err_chunk_raw": 0.0}
    n_ann = []
    for batch in batches:
        args, kw = model_inputs(batch, tokenizer, device)
        with torch.no_grad():
            ref = float(model(*args, step=step, total_steps=total, **kw)["loss"])   # also applies its clamps
            raw = {"image": model.encode_image(args[0], project=False),
                   "box_image": model.encode_image(args[1], project=False),
                   "caption": model.encode_text(args[2], project=False),
                   "box_text": model.encode_text(args[3], project=False)}
            if kw.get("hier_rows") is not None and kw["hier_rows"].numel() > 0:
                raw["hier"] = model.encode_text(kw["hier_tokens"], project=False)
        n_ann.append(int(kw["hier_rows"].numel()) if "hier_rows" in kw else 0)
        raw = {k: v.detach().requires_grad_() for k, v in raw.items()}
        s = torch.ones((), device=device, requires_grad=True)
        E = embed(model, raw, s, kw)
        terms, active = loss_terms(model, E, kw, step, total)
        if names is None:
            names = [t for t in TERM_ORDER if t in terms]
            acc = {t: {"weight": float(terms[t][0]), "value": 0.0, "dTds": 0.0, "dTds_shrink": 0.0,
                       "dTds_grow": 0.0, "active": [0, 0],
                       "force_sum": {e: 0.0 for e in ENTITIES}, "force_n": {e: 0 for e in ENTITIES}} for t in names}
            flat = {g: torch.zeros(len(names), sum(p.numel() for p in ps) + 1, device=device)
                    for g, (ps, _) in groups.items()}
        if [t for t in TERM_ORDER if t in terms] != names:
            raise RuntimeError(f"term set changed between batches: {sorted(terms)} vs {names}")
        total_w = float(sum(w * v for w, v in terms.values()))
        checks["max_rel_err_total"] = max(checks["max_rel_err_total"], abs(total_w - ref) / max(abs(ref), 1e-12))

        # finite difference of every weighted term in s
        with torch.no_grad():
            raw_d = {k: v.detach() for k, v in raw.items()}
            plus = loss_terms(model, embed(model, raw_d, 1.0 + _A.fd_eps, kw), kw, step, total)[0]
            minus = loss_terms(model, embed(model, raw_d, 1.0 - _A.fd_eps, kw), kw, step, total)[0]

        ent = [e for e in BASE_ENTITIES] + (["H"] if "H" in E else [])
        raw_keys = list(raw)
        alphas = [groups["text"][1], groups["image"][1]]
        u = {e: losses.hier_radius(E[e].detach(), curv).double() for e in ent}
        raw_grads = {}
        for i, t in enumerate(names):
            w, v = terms[t]
            a = acc[t]
            a["value"] += float(v)
            a["active"][0] += active.get(t, (0, 0))[0]
            a["active"][1] += active.get(t, (0, 0))[1]
            a["dTds_shrink"] += float(w * v - w * minus[t][1]) / _A.fd_eps
            a["dTds_grow"] += float(w * plus[t][1] - w * v) / _A.fd_eps
            inputs = [E[e] for e in ent] + [s] + [raw[k] for k in raw_keys] + alphas
            # A term with no graph (L_chain / L_rad of a batch without annotated rows) has zero gradients.
            g = (torch.autograd.grad(w * v, inputs, retain_graph=True, allow_unused=True) if v.requires_grad
                 else [None] * len(inputs))
            g_ent, g_s = g[:len(ent)], g[len(ent)]
            g_raw, g_alpha = g[len(ent) + 1:len(ent) + 1 + len(raw_keys)], g[len(ent) + 1 + len(raw_keys):]
            ds_identity = 0.0
            for e, ge in zip(ent, g_ent):
                ge = torch.zeros_like(E[e]) if ge is None else ge
                du = radial_derivative(ge, E[e].detach(), curv)
                ds_identity += float((du * (u[e] - rho_min)).sum())
                if e == "H":
                    for k in range(HIER_NUM_LEVELS):
                        a["force_sum"][f"H{k + 1}"] += float(du[:, k].sum())
                        a["force_n"][f"H{k + 1}"] += du.shape[0]
                else:
                    a["force_sum"][e] += float(du.sum())
                    a["force_n"][e] += du.shape[0]
            dTds = 0.0 if g_s is None else float(g_s)
            a["dTds"] += dTds
            checks["max_rel_err_ds_identity"] = max(checks["max_rel_err_ds_identity"],
                                                    abs(ds_identity - dTds) / max(abs(dTds), 1e-9))
            raw_grads[t] = {k: gr for k, gr in zip(raw_keys, g_raw) if gr is not None and gr.abs().max() > 0}
            for gname, ga in zip(("text", "image"), g_alpha):
                if ga is not None:
                    flat[gname][i, -1] += ga.reshape(())

        # parameter gradients: VJPs of the raw-output gradients through the encoders, chunk by chunk
        sources = {"image": ("image", args[0]), "box_image": ("image", args[1]),
                   "caption": ("text", args[2]), "box_text": ("text", args[3])}
        if "hier" in raw:
            sources["hier"] = ("text", kw["hier_tokens"])
        for key, (gname, inputs) in sources.items():
            todo = [(i, raw_grads[t][key]) for i, t in enumerate(names) if key in raw_grads.get(t, {})]
            if not todo:
                continue
            params = groups[gname][0]
            for lo in range(0, len(inputs), _A.chunk):
                hi = min(lo + _A.chunk, len(inputs))
                out = (model.encode_image(inputs[lo:hi], project=False) if gname == "image"
                       else model.encode_text(list(inputs[lo:hi]), project=False))
                checks["max_abs_err_chunk_raw"] = max(checks["max_abs_err_chunk_raw"],
                                                      float((out.detach() - raw[key][lo:hi].detach()).abs().max()))
                for j, (i, gr) in enumerate(todo):
                    gp = torch.autograd.grad(out, params, grad_outputs=gr[lo:hi], retain_graph=j + 1 < len(todo),
                                             allow_unused=True)
                    flat[gname][i, :-1] += torch.cat([torch.zeros(p.numel(), device=device) if x is None
                                                      else x.reshape(-1) for p, x in zip(params, gp)])
                del out
        del raw, E, terms, raw_grads
        torch.cuda.empty_cache()

    nb = len(batches)
    for g in flat.values():
        g /= nb
    gram = flat["text"] @ flat["text"].T
    norm = gram.diagonal().clamp_min(1e-30).sqrt()
    cos = (gram / norm[:, None] / norm[None, :]).cpu().tolist()
    res = {}
    for i, t in enumerate(names):
        a = acc[t]
        res[t] = {
            "weight": a["weight"], "value": a["value"] / nb,
            "active": a["active"][0] / a["active"][1] if a["active"][1] else None,
            "force": {e: (a["force_sum"][e] / a["force_n"][e] if a["force_n"][e] else None) for e in ENTITIES},
            "force_n": a["force_n"],
            "dTds": a["dTds"] / nb, "dTds_shrink": a["dTds_shrink"] / nb, "dTds_grow": a["dTds_grow"] / nb,
            "gnorm_text": float(flat["text"][i].norm()), "gnorm_image": float(flat["image"][i].norm()),
        }
    return {"terms": res, "term_names": names, "cos_text": cos, "n_ann": n_ann, "checks": checks}


def checkpoint_steps(arm_dir: str) -> list[int]:
    return sorted(int(m.group(1)) for f in glob.glob(os.path.join(arm_dir, "checkpoint_*.pth"))
                  if (m := re.fullmatch(r"checkpoint_(\d{8})\.pth", os.path.basename(f))))


def run(_A):
    device = torch.device("cuda")
    os.makedirs(_A.json_dir, exist_ok=True)
    for arm in _A.arms:
        steps = _A.steps or checkpoint_steps(os.path.join(_A.train_dir, arm))
        todo = [st for st in steps if _A.overwrite or not os.path.exists(os.path.join(_A.json_dir, f"{arm}_{st}.json"))]
        if not todo:
            print(f"[{arm}] nothing to do (steps {steps})", flush=True)
            continue
        cfg = LazyConfig.load(f"configs/fixed/{arm}.py")
        if cfg.model.entailment_cfg.aperture.mode != "domain" or cfg.model.entailment_cfg.get("pos_box_text_image"):
            raise NotImplementedError(f"{arm}: only domain-aperture arms with the four positive pairs")
        batches = fixed_batches(cfg, _A)
        sha = sample_sha1(batches)
        model = LazyFactory.build_model(cfg, device).eval()
        total = int(cfg.train.num_iterations)
        for st in todo:
            ckpt = os.path.join(_A.train_dir, arm, f"checkpoint_{st:08d}.pth")
            iteration = CheckpointManager(model=model).load(ckpt, model_only=True)
            if iteration != st:
                raise RuntimeError(f"{ckpt}: iteration {iteration} != {st}")
            out = analyse_checkpoint(model, batches, st, total, _A)
            out.update(arm=arm, step=st, total_steps=total, sample_sha1=sha, curv=float(model.curv.exp()),
                       theta_max_deg=math.degrees(losses.theta_max_at(st, total, model.entailment_cfg.aperture)),
                       lambda_neg=losses.lambda_neg_at(st, total, model.entailment_cfg.negatives),
                       n_batches=len(batches), batch_size=_A.batch_size, shards=_A.shards)
            with open(os.path.join(_A.json_dir, f"{arm}_{st}.json"), "w") as f:
                json.dump(out, f, indent=1)
            print(f"[{arm} @ {st}] checks {out['checks']} n_ann {out['n_ann']}", flush=True)
            for t in out["term_names"]:
                r = out["terms"][t]
                print(f"   {t:22s} w={r['weight']:.4g} value={r['value']:.5f} active={r['active']} "
                      f"dTds={r['dTds']:+.3e} shrink={r['dTds_shrink']:+.3e} grow={r['dTds_grow']:+.3e} "
                      f"|g_text|={r['gnorm_text']:.3e} "
                      f"|g_image|={r['gnorm_image']:.3e}", flush=True)
        del model
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- report

def _fmt(v) -> str:
    return "" if v is None else f"{v:.6g}"


def report(_A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for arm in _A.arms:
        for path in glob.glob(os.path.join(_A.json_dir, f"{arm}_*.json")):
            if re.fullmatch(rf"{re.escape(arm)}_\d+\.json", os.path.basename(path)):
                runs.append(json.load(open(path)))
    runs.sort(key=lambda r: (_A.arms.index(r["arm"]), r["step"]))
    if not runs:
        raise SystemExit(f"no JSONs for {_A.arms} in {_A.json_dir}")
    shas = {r["sample_sha1"] for r in runs}
    if len(shas) > 1:
        print(f"[warn] the runs used {len(shas)} different batch sets: {sorted(shas)}")

    header = (["arm", "step", "term", "weight", "value", "weighted", "active"] + [f"force_{e}" for e in ENTITIES]
              + ["dTds", "dTds_shrink", "dTds_grow", "gnorm_text", "gnorm_image"])
    rows = []
    for r in runs:
        for t in r["term_names"]:
            d = r["terms"][t]
            rows.append([r["arm"], str(r["step"]), t, _fmt(d["weight"]), _fmt(d["value"]),
                         _fmt(d["weight"] * d["value"]), _fmt(d["active"])]
                        + [_fmt(d["force"][e]) for e in ENTITIES]
                        + [_fmt(d[k]) for k in ("dTds", "dTds_shrink", "dTds_grow", "gnorm_text", "gnorm_image")])
    os.makedirs(os.path.dirname(_A.tsv) or ".", exist_ok=True)
    with open(_A.tsv, "w") as f:
        f.write("\t".join(header) + "\n" + "".join("\t".join(x) + "\n" for x in rows))
    cos_tsv = _A.tsv.replace(".tsv", "_cos_text.tsv")
    with open(cos_tsv, "w") as f:
        f.write("arm\tstep\tterm_a\tterm_b\tcos\n")
        for r in runs:
            n = r["term_names"]
            for i in range(len(n)):
                for j in range(i + 1, len(n)):
                    f.write(f"{r['arm']}\t{r['step']}\t{n[i]}\t{n[j]}\t{r['cos_text'][i][j]:.6f}\n")
    print(f"== {_A.tsv} ({len(rows)} rows), {cos_tsv}")

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    toward, outward = "#2a78d6", "#e34948"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

    # per checkpoint: radial force per entity (small multiples), one bar per term, colour = direction
    for r in runs:
        names = r["term_names"]
        ents = [e for e in ENTITIES if any(r["terms"][t]["force"][e] is not None for t in names)]
        fig, axes = plt.subplots(2, math.ceil(len(ents) / 2), figsize=(3.3 * math.ceil(len(ents) / 2), 7.2),
                                 sharey=True, squeeze=False)
        for ax, e in zip(axes.flat, ents):
            vals = [r["terms"][t]["force"][e] or 0.0 for t in names]
            y = np.arange(len(names))
            ax.barh(y, vals, height=0.6, color=[toward if v > 0 else outward for v in vals])
            ax.axvline(0, color=muted, lw=0.8)
            ax.set_yticks(y, names)
            ax.invert_yaxis()
            ax.set_title(f"{e}  (n={max(r['terms'][t]['force_n'][e] for t in names)})", color=ink, fontsize=9)
            ax.grid(axis="x", color=grid, lw=0.6)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
            lim = max(1e-12, max(abs(v) for v in vals)) * 1.15
            ax.set_xlim(-lim, lim)
        for ax in list(axes.flat)[len(ents):]:
            ax.axis("off")
        fig.suptitle(f"{r['arm']} @ {r['step']}: mean w·∂T/∂u per instance (blue > 0: descent moves it toward "
                     f"the origin; red < 0: outward). x-scale per panel.", color=ink, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(_A.json_dir, f"radial_{r['arm']}_{r['step']}.png"), dpi=130)
        plt.close(fig)

    # every term vs step: one panel per term, one line per arm
    terms = [t for t in TERM_ORDER if any(t in r["term_names"] for r in runs)]
    ncol = 4
    fig, axes = plt.subplots(math.ceil(len(terms) / ncol), ncol, figsize=(3.4 * ncol, 2.6 * math.ceil(len(terms) / ncol)),
                             squeeze=False)
    arms = list(dict.fromkeys(r["arm"] for r in runs))
    colour = {a: PALETTE[ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER) % len(PALETTE)] for a in arms}
    for ax, t in zip(axes.flat, terms):
        for a in arms:
            pts = [(r["step"], r["terms"][t]["weight"] * r["terms"][t]["value"]) for r in runs
                   if r["arm"] == a and t in r["term_names"]]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=colour[a], lw=2, marker="o", ms=4, label=a)
        ax.set_title(t, color=ink, fontsize=9)
        ax.grid(color=grid, lw=0.6)
        ax.set_xlabel("step", fontsize=8)
    for ax in list(axes.flat)[len(terms):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", frameon=False, ncol=1)
    fig.suptitle("weighted term w·T vs step (mean over the 8 fixed batches)", color=ink, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(_A.json_dir, "terms_vs_step.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"== plots in {_A.json_dir}")


if __name__ == "__main__":
    _A = parser.parse_args()
    report(_A) if _A.report else run(_A)
