"""
deep_hierarchy_probe -- 6-level radial monotonicity (H1 < H2 < H3 < H4 < box_text
< full_text) on HyperHi5 records. Statistics: geometry_report/deep_hierarchy.py.

    # 1. once: resolve + freeze the n=1000 record manifest (CPU)
    python scripts/deep_hierarchy_probe.py freeze
    # 2. per arm: encode the six texts (GPU; reuses extract_embeddings.py's encode path)
    python scripts/deep_hierarchy_probe.py extract --checkpoint CKPT --train-config CFG --out X.npz
    # 3. per arm report + combined TSV (CPU)
    python scripts/deep_hierarchy_probe.py report --arms c11 c12 ... --npz-pattern ... --tsv ...

Records. HyperHi5 (`v1/json_pairwise/<shard>.json`, the files the training-time
ExtendedGroundedDatasetTarMapper / HierChainGroundedMapper read) maps GRIT key -> `parentNNN` (box) ->
`original.hierarchy`, a 5-string chain from the box caption itself (index 0,
verified identical to the tar's `parentNNN.txt`) to the most general term
(index 4). A record is one (key, box):
    H1 = hierarchy[4], H2 = hierarchy[3], H3 = hierarchy[2], H4 = hierarchy[1],
    box_text = <key>.<parentNNN>.txt, full_text = <key>.child.txt   (from the GRIT tar)
Eligible boxes: the 5 chain strings plus the full caption are 6 distinct
strings (case/whitespace-insensitive) -- identical strings encode to an
identical radius, which strict `<` would score as a chain break by
construction rather than by geometry. One eligible box per key (uniform,
seeded), then n keys uniformly without replacement, so records share no
entity. Pool = shards 02049 + 02050 (02050 alone is the grit_native_1k shard
but has only 998 eligible keys).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tarfile

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_embeddings as EE   # noqa: E402  -- reuse its encode/geometry path verbatim

from geometry_report import deep_hierarchy as DH   # noqa: E402
from hycoclip import losses   # noqa: E402
from hycoclip import probe_sets as PS   # noqa: E402
from hycoclip.config import LazyConfig, LazyFactory   # noqa: E402
from hycoclip.losses import theta_max_at   # noqa: E402
from hycoclip.tokenizer import Tokenizer   # noqa: E402
from hycoclip.utils.checkpointing import CheckpointManager   # noqa: E402

HH5_DIR = "datasets/train/HyperHi5/v1/json_pairwise"
GRIT_DIR = "datasets/train/GRIT/tar_fitted"
DEFAULT_SHARDS = ("02049", "02050")
MANIFEST = os.path.join(PS.FROZEN_DIR, "deep_hier_1k.json")


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def resolve_records(shards, n: int, seed: int) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    per_key: dict[str, list[dict]] = {}
    stats = {"shards": list(shards), "annotated_boxes": 0, "ineligible_duplicate_strings": 0,
             "h0_mismatch_box_text": 0}
    for shard in shards:
        hh5 = json.load(open(os.path.join(HH5_DIR, f"{shard}.json")))
        with tarfile.open(os.path.join(GRIT_DIR, f"{shard}.tar")) as t:
            txt = {m.name: t.extractfile(m).read().decode("utf-8") for m in t if m.name.endswith(".txt")}
        for key in sorted(hh5):
            for pid in sorted(hh5[key]):
                ann = hh5[key][pid]
                if not isinstance(ann, dict) or not ann:
                    continue
                stats["annotated_boxes"] += 1
                h = ann["original"]["hierarchy"]
                box, full = txt[f"{key}.{pid}.txt"], txt[f"{key}.child.txt"]
                if h[0] != box:
                    stats["h0_mismatch_box_text"] += 1
                    continue
                texts = [h[4], h[3], h[2], h[1], box, full]
                if len({_norm(s) for s in texts}) < 6:
                    stats["ineligible_duplicate_strings"] += 1
                    continue
                per_key.setdefault(key, []).append({"key": key, "box": pid, "shard": shard,
                                                    **dict(zip(DH.LEVELS, texts))})
    keys = sorted(per_key)
    stats["eligible_keys"] = len(keys)
    if len(keys) < n:
        raise RuntimeError(f"only {len(keys)} eligible keys in shards {shards}, need {n}")
    chosen = sorted(rng.choice(len(keys), size=n, replace=False))
    records = []
    for i in chosen:
        cands = per_key[keys[i]]
        records.append(cands[int(rng.integers(len(cands)))])
    return records, stats


def _record_ids(records) -> list[str]:
    return [f"{r['key']}.{r['box']}" for r in records]


def _hash(ids) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def cmd_freeze(_A):
    records, stats = resolve_records(_A.shards, _A.n_samples, _A.seed)
    ids = _record_ids(records)
    manifest = {"probe_set": "deep_hier_1k", "hh5_dir": HH5_DIR, "grit_dir": GRIT_DIR, "shards": list(_A.shards),
                "seed": _A.seed, "n_samples": _A.n_samples, "stats": stats, "record_ids": ids, "sha256": _hash(ids)}
    with open(_A.manifest, "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(stats))
    print(f"froze {len(ids)} records to {_A.manifest} (sha256={manifest['sha256'][:12]}...)")


def load_frozen_records(manifest_path: str) -> list[dict]:
    m = json.load(open(manifest_path))
    records, _ = resolve_records(m["shards"], m["n_samples"], m["seed"])
    ids = _record_ids(records)
    if ids != m["record_ids"] or _hash(ids) != m["sha256"]:
        raise RuntimeError(f"resolved deep_hier records drift from the frozen manifest {manifest_path}; "
                           f"refusing to silently resubset.")
    return records


def _load_arm(checkpoint: str, train_config: str, device, init_seed: int | None = None):
    """
    Build the model of `train_config` and load `checkpoint` into it. Returns
    `(model, train_cfg, iteration, theta_max)`, theta_max being the arm's value at
    the checkpoint's own step (domain) or 1.0 (meru), as in extract_embeddings.main.

    `checkpoint == "init"` evaluates the freshly initialised model instead:
    `torch.manual_seed(init_seed)` then build, the same order `scripts/train.py`
    uses on rank 0 (whose weights DDP broadcasts), i.e. the step-0 weights.
    """
    train_cfg = LazyConfig.load(train_config)
    if checkpoint == "init":
        torch.manual_seed(init_seed)
        model = LazyFactory.build_model(train_cfg, device).eval()
        iteration = 0
    else:
        model = LazyFactory.build_model(train_cfg, device).eval()
        iteration = CheckpointManager(model=model).load(checkpoint, model_only=True)
    logger.info(f"checkpoint iteration {iteration}")

    # Same aperture/theta_max convention as extract_embeddings.main (hyperbolic arms only).
    cfg = model.entailment_cfg
    if cfg.aperture.mode == "domain":
        step = iteration if iteration is not None and iteration >= 0 else int(train_cfg.train.num_iterations)
        theta_max = theta_max_at(step, int(train_cfg.train.num_iterations), cfg.aperture)
    else:
        theta_max = 1.0
    return model, train_cfg, iteration, theta_max


def cmd_extract(_A):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_frozen_records(_A.manifest)
    keys = _record_ids(records)

    model, train_cfg, iteration, theta_max = _load_arm(_A.checkpoint, _A.train_config, device)
    cfg = model.entailment_cfg
    curv64 = model.curv.exp().detach().to("cpu", dtype=torch.float64)

    tokenizer = Tokenizer()
    payload = {"sample_key": np.array(keys, dtype=object), "curv": np.float64(curv64.item()),
               "checkpoint_iteration": np.int64(iteration), "checkpoint_path": _A.checkpoint,
               "train_config_path": _A.train_config, "aperture_mode": cfg.aperture.mode,
               "probe_set_name": "deep_hier_1k", "levels": np.array(DH.LEVELS, dtype=object)}
    with torch.no_grad():
        for lv in DH.LEVELS:
            batch = PS.ProbeSetBatch(keys=keys, texts=[r[lv] for r in records])
            enc = EE.encode_entity(model, tokenizer, batch, device, _A.batch_size, project=True)
            geo = EE.entity_geometry(enc["feats"], curv64, cfg.aperture, theta_max)
            for fld in ("d_geo", "rho_sp", "aper"):
                payload[f"{lv}/{fld}"] = geo[fld].numpy().astype(np.float64)
            payload[f"{lv}/token_len"] = enc["token_len"].numpy().astype(np.int64)
            payload[f"{lv}/text"] = np.array(batch.texts, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(_A.out)) or ".", exist_ok=True)
    np.savez(_A.out, **payload)
    logger.info(f"wrote {len(keys)} records x {len(DH.LEVELS)} levels to {_A.out}")


# ----------------------------------------------------------------------------- hierchain
# Offline diagnostics of the score-weighted hierarchy chain (models2.HyCoCLIPHierChain).
# Records: EVERY annotated box of the probe shards with a usable chain (not the
# deep_hier_1k manifest, which drops boxes with repeated strings and so could not
# reproduce the training pair mask). Chain selection, scores and the valid-pair mask
# come from webdataset_mapper.hier_chain_fields, the per-pair quantities from
# losses.hier_chain_terms / reduce_hier_chain_terms: the same code training runs.

HIER_POSITIONS = ("box_text", "H1", "H2", "H3", "H4")
HIER_DEFAULT_CONFIG = "configs/fixed/c16_hierchain.py"   # its `hier` block, for arms trained without one


def hier_records(shards, use_proposed: bool) -> list[dict]:
    from hycoclip.data.webdataset_mapper import hier_chain_fields
    records = []
    for shard in shards:
        hh5 = json.load(open(os.path.join(HH5_DIR, f"{shard}.json")))
        with tarfile.open(os.path.join(GRIT_DIR, f"{shard}.tar")) as t:
            txt = {m.name: t.extractfile(m).read().decode("utf-8") for m in t if m.name.endswith(".txt")}
        for key in sorted(hh5):
            for pid in sorted(hh5[key]):
                box = txt.get(f"{key}.{pid}.txt")
                fields = hier_chain_fields(hh5[key][pid], box, use_proposed) if box is not None else None
                if fields is None:
                    continue
                texts, scores, valid, used_proposed = fields
                records.append({"id": f"{key}.{pid}", "texts": [box, *texts], "scores": scores,
                                "valid": valid, "proposed": used_proposed,
                                "caption": txt[f"{key}.child.txt"]})
    return records


def hier_extract(label, checkpoint, train_config, records, out_npz, device, batch_size, init_seed):
    # meru-mode arms (hycoclip_vanila) are extracted too; cmd_hierchain then reports hier_order_stats only
    model, train_cfg, iteration, theta_eval = _load_arm(checkpoint, train_config, device, init_seed)
    keys = [r["id"] for r in records]
    tokenizer = Tokenizer()
    payload = {"sample_key": np.array(keys, dtype=object), "curv": np.float64(model.curv.exp().item()),
               "checkpoint_iteration": np.int64(iteration), "checkpoint_path": checkpoint,
               "train_config_path": train_config, "theta_eval": np.float64(theta_eval),
               "theta_final": np.float64(model.entailment_cfg.aperture.theta_max_final),
               "aperture_cfg": json.dumps(OmegaConf.to_container(model.entailment_cfg.aperture)),
               "scores": np.array([r["scores"] for r in records], dtype=np.float32),
               "valid": np.array([r["valid"] for r in records], dtype=bool),
               "proposed": np.array([r["proposed"] for r in records], dtype=bool)}
    with torch.no_grad():
        for k, pos in enumerate(HIER_POSITIONS):
            batch = PS.ProbeSetBatch(keys=keys, texts=[r["texts"][k] for r in records])
            enc = EE.encode_entity(model, tokenizer, batch, device, batch_size, project=True)
            payload[f"{pos}/spatial"] = enc["feats"].float().cpu().numpy()
        batch = PS.ProbeSetBatch(keys=keys, texts=[r["caption"] for r in records])
        payload["caption/spatial"] = EE.encode_entity(model, tokenizer, batch, device, batch_size, project=True)["feats"].float().cpu().numpy()
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)) or ".", exist_ok=True)
    np.savez(out_npz, **payload)
    logger.info(f"{label}: wrote {len(keys)} chains to {out_npz}")


def hier_stats(npz, hier_cfg) -> list[tuple[str, str, float]]:
    """(statistic, key, value) rows; L_chain/L_rad/active fractions at the checkpoint's
    own theta_max (what training optimised at that step), omega medians at the final one."""
    aperture_cfg = OmegaConf.create(json.loads(str(npz["aperture_cfg"])))
    curv = torch.tensor(float(npz["curv"]))
    chain = torch.stack([torch.from_numpy(npz[f"{p}/spatial"]) for p in HIER_POSITIONS], dim=1)
    scores, valid = torch.from_numpy(npz["scores"]), torch.from_numpy(npz["valid"])
    n_ann = chain.shape[0]

    has_caption = "caption/spatial" in npz.files
    if hier_cfg.caption_link and not has_caption:
        raise ValueError("caption_link arm but the npz has no caption/spatial; re-extract with --force")
    caption = torch.from_numpy(npz["caption/spatial"]) if has_caption else None
    terms = losses.hier_chain_terms(chain, scores, valid, curv, float(npz["theta_eval"]), hier_cfg, aperture_cfg,
                                    caption if hier_cfg.caption_link else None)
    red = losses.reduce_hier_chain_terms(terms, hier_cfg)
    rows = [("n_ann", "all", n_ann), ("proposed_frac", "all", float(npz["proposed"].mean())),
            ("theta_eval_deg", "all", math.degrees(float(npz["theta_eval"]))),
            ("L_chain", "all", red["L_chain"].item()), ("L_rad", "all", red["L_rad"].item()),
            ("L_h", "all", red["L_h"].item())]
    for l in range(4):
        sel = terms["levels"] == l
        n_valid = int(sel.sum())
        rows.append(("valid_frac", f"pair{l}", n_valid / max(1, n_ann)))
        for stat, vals in (("hinge_active_frac", terms["hinge"][sel] > 0),
                           ("margin_active_frac", terms["margin"][sel] > 0),
                           ("mean_s_hat", terms["s_hat"][sel]),
                           ("order_rate_u_parent_lt_u_child", terms["u_parent"][sel] < terms["u_child"][sel])):
            rows.append((stat, f"pair{l}", vals.float().mean().item() if n_valid else float("nan")))
    if terms["cap_hinge"] is not None:   # caption link T -> box_text (hier.caption_link)
        for stat, vals in (("hinge_active_frac", terms["cap_hinge"] > 0),
                           ("margin_active_frac", terms["cap_margin"] > 0),
                           ("order_rate_u_parent_lt_u_child", terms["cap_u_parent"] < terms["cap_u_child"])):
            rows.append((stat, "pair_caption", vals.float().mean().item()))
    if hier_cfg.box_text_floor_delta > 0:
        floor = losses.box_text_floor_loss(chain[:, 0], curv, hier_cfg, aperture_cfg)
        rows.append(("L_floor_annotated", "box_text", floor.item()))
        rows.append(("floor_active_frac", "box_text", (losses.hier_radius(chain[:, 0], curv)
                     < aperture_cfg.rho_min + hier_cfg.box_text_floor_delta).float().mean().item()))
    theta_final = float(npz["theta_final"])
    positions = list(enumerate(HIER_POSITIONS)) + ([(None, "caption")] if has_caption else [])
    for k, pos in positions:
        x = chain[:, k] if k is not None else caption
        rows.append(("median_u", pos, losses.hier_radius(x, curv).median().item()))
        rows.append(("median_omega_deg_final", pos,
                     math.degrees(losses.aperture(x, curv, aperture_cfg, theta_final).median().item())))
    return rows


def hier_order_stats(npz) -> list[tuple[str, str, float]]:
    """The loss-free rows of hier_stats (valid fractions, order rates, median u) for an arm whose aperture
    mode has no chain loss (meru; check_hier_chain_cfg): the same valid-pair mask, pair l = (child H_l,
    parent H_{l+1}) with H_0 = box_text, and the same u = losses.hier_radius."""
    curv = torch.tensor(float(npz["curv"]))
    u = {p: losses.hier_radius(torch.from_numpy(npz[f"{p}/spatial"]), curv) for p in HIER_POSITIONS}
    if "caption/spatial" in npz.files:
        u["caption"] = losses.hier_radius(torch.from_numpy(npz["caption/spatial"]), curv)
    valid = torch.from_numpy(npz["valid"])
    n_ann = valid.shape[0]
    rows = [("n_ann", "all", n_ann), ("proposed_frac", "all", float(npz["proposed"].mean())),
            ("theta_eval_deg", "all", math.degrees(float(npz["theta_eval"])))]
    for l in range(4):
        sel = valid[:, l]
        n_valid = int(sel.sum())
        order = u[HIER_POSITIONS[l + 1]][sel] < u[HIER_POSITIONS[l]][sel]
        rows.append(("valid_frac", f"pair{l}", n_valid / max(1, n_ann)))
        rows.append(("order_rate_u_parent_lt_u_child", f"pair{l}",
                     order.float().mean().item() if n_valid else float("nan")))
    for pos, x in u.items():
        rows.append(("median_u", pos, x.median().item()))
    return rows


def cmd_hierchain(_A):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_proposed = _A.chain == "proposed"
    records = hier_records(_A.shards, use_proposed)
    logger.info(f"hierchain: {len(records)} annotated boxes in shards {_A.shards} (chain={_A.chain})")
    default_hier = LazyConfig.load(HIER_DEFAULT_CONFIG).hier
    out_rows = []
    for label, checkpoint, train_config in _A.arm:
        npz_path = _A.npz_pattern.format(arm=label)
        if _A.force or not os.path.exists(npz_path):
            hier_extract(label, checkpoint, train_config, records, npz_path, device, _A.batch_size, _A.init_seed)
        npz = np.load(npz_path, allow_pickle=True)
        aperture_cfg = OmegaConf.create(json.loads(str(npz["aperture_cfg"])))
        if aperture_cfg.mode == "domain":
            train_cfg = LazyConfig.load(str(npz["train_config_path"]))
            rows = hier_stats(npz, losses.check_hier_chain_cfg(train_cfg.get("hier", default_hier), aperture_cfg))
        else:
            rows = hier_order_stats(npz)
        it = int(npz["checkpoint_iteration"])
        for stat, key, value in rows:
            out_rows.append((label, str(it), _A.chain, stat, key, f"{value:.6g}"))
    os.makedirs(os.path.dirname(os.path.abspath(_A.tsv)) or ".", exist_ok=True)
    with open(_A.tsv, "w") as f:
        f.write("\t".join(("arm", "iteration", "chain", "statistic", "key", "value")) + "\n")
        for row in out_rows:
            f.write("\t".join(row) + "\n")
    print(f"wrote {_A.tsv} ({len(out_rows)} rows)")


def _report_one(args):
    arm, path, R, seed, mde_rep, out_stem = args
    npz = np.load(path, allow_pickle=True)
    rep = DH.build_report(npz, R=R, seed=seed, mde_replicates=mde_rep)
    text = DH.format_report(rep, arm)
    stem = out_stem
    with open(stem + ".txt", "w") as f:
        f.write(text + "\n")
    with open(stem + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print(text, flush=True)
    return arm, rep


def cmd_report(_A):
    from multiprocessing import Pool
    jobs = [(arm, _A.npz_pattern.format(arm=arm), _A.R, _A.seed, _A.mde_replicates,
             _A.out_pattern.format(arm=arm)) for arm in _A.arms]
    with Pool(min(len(jobs), _A.workers)) as p:
        results = dict(p.map(_report_one, jobs))
    with open(_A.tsv, "w") as f:
        f.write("\t".join(DH.TSV_COLUMNS) + "\n")
        for arm in _A.arms:
            for row in DH.tsv_rows(arm, results[arm]):
                f.write("\t".join(row) + "\n")
    print(f"wrote {_A.tsv}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    f.add_argument("--n-samples", type=int, default=1000)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--manifest", default=MANIFEST)
    e = sub.add_parser("extract")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--train-config", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--manifest", default=MANIFEST)
    e.add_argument("--batch-size", type=int, default=128)
    r = sub.add_parser("report")
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--npz-pattern", default="output_validation/deep_hier_n1000_{arm}_20k.npz")
    r.add_argument("--out-pattern", default="output_validation/deep_probe_{arm}_20k",
                   help="Per-arm report stem (.txt/.json appended).")
    r.add_argument("--tsv", default="output_validation/deep_probe_20k.tsv")
    r.add_argument("--R", type=int, default=10000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--mde-replicates", type=int, default=1000)
    r.add_argument("--workers", type=int, default=6)
    h = sub.add_parser("hierchain", help="Offline diagnostics of the score-weighted hierarchy chain.")
    h.add_argument("--arm", nargs=3, action="append", required=True, metavar=("LABEL", "CKPT", "CFG"),
                   help="Repeatable. CKPT may be 'init' (freshly initialised model, seeded with --init-seed).")
    h.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    h.add_argument("--chain", choices=("proposed", "original"), default="proposed",
                   help="Same chain for every arm; 'proposed' matches use_proposed=True in the *_hierchain configs.")
    h.add_argument("--npz-pattern", default="output_validation/hierchain_{arm}.npz")
    h.add_argument("--tsv", default="output_validation/hierchain_probe.tsv")
    h.add_argument("--batch-size", type=int, default=128)
    h.add_argument("--init-seed", type=int, default=0)
    h.add_argument("--force", action="store_true", help="Re-extract even if the npz exists.")
    _A = p.parse_args()
    {"freeze": cmd_freeze, "extract": cmd_extract, "report": cmd_report, "hierchain": cmd_hierchain}[_A.cmd](_A)


if __name__ == "__main__":
    main()
