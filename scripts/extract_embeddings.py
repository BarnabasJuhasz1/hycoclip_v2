#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Extract per-entity geometric quantities (tangent/spatial coordinates, radii,
half-aperture) for a probe set, from a trained checkpoint, using the SAME
source of truth (train config) the checkpoint was trained under -- aperture
mode, curvature init, rho_min, theta_max_final all come from
--train_config, not from a re-typed default.

Deterministic and single-process: fixed seed, no dataloader shuffling
(buffer_size=0), sorted sample ids (by each probe set's own stable key,
assigned after collection so the id order does not depend on read order).
num_workers=0 -- this is a small offline analysis run, not a training loop,
and the whole point here is reproducibility over throughput.

The probe set itself (which entity types exist, which directed pairs are
defined, how samples are resolved and, for grit_native, hash-verified
against a frozen manifest) comes from `hycoclip.probe_sets` -- see that
module's registry (`--probe-set-name`, default "grit_native") for what's
available. A probe set that doesn't produce a given entity type (e.g.
cifar100_hier has no images) simply has no `{entity}/*` keys in the output
.npz, rather than empty arrays.

Memory scaling caveat for grit_native at large --n-samples: `ProbeSet.build()`
(for image-bearing probe sets) materializes every sample's full-resolution
image tensor before this script encodes ANY of them (`_build_grit_native`
stacks all N `image`/`box_image` tensors into one `ProbeSetBatch`) -- O(N)
peak memory (~1.2MB/sample for both full+box at 224x224x3 float32, so
~6GB at N=5000), not O(batch_size). This was never exercised above N=24
before the n=5000 grit_native re-freeze (see probe_sets_frozen/grit_native.json)
and was confirmed (this repo's `keys_only=True` freeze-path fix does NOT
apply here -- that only trims `freeze_grit_native`'s own resolution pass,
not this script's real encode path) to OOM-kill a memory-constrained host at
N=5000. Streaming batch-by-batch encoding (interleaving `ProbeSet.build()`
and the model forward pass instead of doing all of the former before any of
the latter) would fix this in O(batch_size) memory, but is a real change to
this script's data flow, not attempted here -- run large-N extractions on a
host with several GB free (trivial on a real compute node/allocation; not
guaranteed on a shared login node).

Radius conventions (see docs/CONVENTIONS.md for the full picture):
  - "tangent" / "d_geo": the tangent-space vector / its norm, i.e. AFTER
    alpha scaling (and, for domain-mode arms, after enforce_domain) but
    BEFORE exp_map0. Recovered from the model's actual (post-exp_map0)
    output via log_map0 -- exp_map0's exact inverse -- rather than hooking
    an internal tensor, so this script never duplicates model logic.
  - "spatial" / "rho_sp": the Lorentz spatial coordinate / its norm, i.e.
    the model's real output (AFTER exp_map0) -- what aperture()/oxy_angle()
    actually consume.
  - "aper": half-aperture as hycoclip.losses.aperture() computes it, called
    on "spatial" with the SAME theta_max convention hycoclip.diagnostics
    already established (raw/unscaled for meru mode, the live annealed
    value for domain mode) -- see entity_stats() in hycoclip/diagnostics.py.

All derived quantities (tangent, d_geo, rho_sp, aper) are computed on CPU in
float64, deliberately bypassing hycoclip.lorentz's per-function
@torch.autocast(dtype=float32, ...) decorators (which target CUDA and have
no effect on CPU tensors) -- the encoder forward pass itself may run on GPU
for speed, but every quantity written to the .npz is exact float64.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from loguru import logger

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip import probe_sets as PS
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.losses import theta_max_at
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--checkpoint", default=None,
    help="Path to a trained checkpoint (.pth) -- a HyCoCLIP/MERU checkpoint, OR a Euclidean "
         "CLIPBaseline checkpoint (curv -> 0 handled analytically: aperture is undefined, so "
         "downstream saturation.py/violations.py report 'n/a', but operating_point.py and the "
         "aperture-free geometry_report/directed.py, decomposition.py, and supplementary.py "
         "numbers still compute). Required "
         "unless --probe-set-name selects an analytic probe set (synthetic_*), which is "
         "generated with no model/checkpoint at all -- see hycoclip/probe_sets.py.")
_AA("--train_config", default=None,
    help="Path to the train config (.py or saved config.yaml) this checkpoint was "
         "trained under -- aperture mode, curv_init, rho_min, theta_max_final, and "
         "which loss_fn/entailment_cfg to use for aper are all read from here, not "
         "re-specified on the command line. Required iff --checkpoint is.")
_AA("--probe-set-name", default="grit_native_1k", choices=PS.available(),
    help="Which registered probe set to draw from (see hycoclip/probe_sets.py). "
         "Default matches this script's original (pre-registry) behavior.")
_AA("--probe-set", default="datasets/train/GRIT/tar_fitted/02050.tar",
    help="Path or glob to probe-set data, meaning depends on --probe-set-name (a GRIT TAR "
         "path/glob for grit_native; unused for cifar100_hier; the val-set root for the "
         "optional imagenet_val_500/coco_val_500). Omit for probe sets that don't need one.")
_AA("--n-samples", type=int, required=True, default = 1000,help="Number of probe samples to extract.")
_AA("--seed", type=int, default=0,
    help="Seeds the probe set's own sampling (e.g. grit_native's box-index draw and shard "
         "read order). No shuffle buffer is used regardless, so this only affects which "
         "content a sample serves / shard-list ordering, not sample selection or ordering "
         "beyond that. Ignored by probe sets with no randomness (e.g. cifar100_hier).")
_AA("--out", required=True, help="Output .npz path.")
_AA("--batch-size", type=int, default=32, help="Forward-pass batch size (not a determinism knob).")


def entity_geometry(spatial: torch.Tensor, curv64: torch.Tensor, aperture_cfg, theta_max_for_aper: float,
                     euclidean: bool = False) -> dict:
    """spatial: (N, D) model output (post exp_map0 for a hyperbolic model;
    the RAW, un-normalized encoder feature for a Euclidean one -- see
    `euclidean`), any device/dtype. Returns float64 CPU tensors: tangent,
    d_geo, rho_sp, aper.

    euclidean=True (curv -> 0): `exp_map0`/`log_map0` are the identity in
    this limit (`sinh(sqrt(c)*x)/sqrt(c) -> x` as `c -> 0`), so `tangent ==
    spatial` here rather than being recovered via `log_map0` (which would
    divide by curv=0). `aper` is analytically undefined at c=0 (every
    aperture formula divides by `sqrt(c)` or a curvature-scaled radius) --
    filled with NaN rather than computed, so saturation.py/violations.py
    (which both read `{entity}/aper`) can detect this and report "n/a"
    instead of silently producing garbage from a 0/0.
    """
    spatial64 = spatial.detach().to("cpu", dtype=torch.float64)
    rho_sp = spatial64.norm(dim=-1)
    if euclidean:
        tangent64 = spatial64
        d_geo = rho_sp
        aper64 = torch.full_like(rho_sp, float("nan"))
    else:
        tangent64 = L.log_map0(spatial64, curv64)   # exact inverse of exp_map0
        d_geo = tangent64.norm(dim=-1)
        aper64 = losses.aperture(spatial64, curv64, aperture_cfg, theta_max_for_aper)
    return dict(spatial=spatial64, tangent=tangent64, d_geo=d_geo, rho_sp=rho_sp, aper=aper64)


def encode_entity(model, tokenizer, batch: "PS.ProbeSetBatch", device, batch_size: int, project: bool) -> dict:
    """Runs the model's encoder over one entity type's raw content, chunked
    by --batch-size, returning the concatenated (N, D) spatial feats plus
    per-sample token_len (-1 for image entities).

    `project`: True lifts onto the hyperboloid for a HyCoCLIP/MERU model
    (its own meaning of `project=True`, see hycoclip/models2.py); False for
    a Euclidean CLIPBaseline model, where `project=True` would instead mean
    "L2-normalize" -- forcing every embedding to radius exactly 1 and
    destroying the very radius variation this script exists to measure. See
    `main()`'s euclidean-model branch, which picks this correctly."""
    n = len(batch.keys)
    feats_chunks = []
    token_lens: list[int] = []

    if batch.images is not None:
        for start in range(0, n, batch_size):
            chunk = batch.images[start:start + batch_size].to(device)
            feats_chunks.append(model.encode_image(chunk, project=project))
        token_lens = [-1] * n
    else:
        context_length = model.textual.context_length
        for start in range(0, n, batch_size):
            chunk_texts = batch.texts[start:start + batch_size]
            chunk_tokens = tokenizer(chunk_texts)
            token_lens.extend(min(len(t), context_length) for t in chunk_tokens)
            feats_chunks.append(model.encode_text(chunk_tokens, project=project))

    feats = torch.cat(feats_chunks, dim=0)
    return {"feats": feats, "token_len": torch.tensor(token_lens, dtype=torch.int64)}


def main(_A: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(_A.seed)

    probe_set = PS.get(_A.probe_set_name)
    if probe_set.requires_path and not _A.probe_set:
        # Not necessarily fatal -- some path-guarded probe sets (e.g. the
        # optional imagenet_val_500/coco_val_500) are meant to be skipped
        # cleanly rather than erroring when their path is absent.
        logger.info(f"--probe-set-name={_A.probe_set_name!r} normally requires --probe-set; "
                    f"none given, deferring to its own build() to decide whether that's fatal.")

    if probe_set.analytic:
        # No model, no checkpoint, no encoder -- build() already returns the
        # full npz payload (see hycoclip/probe_sets.py's synthetic_* and
        # `ProbeSet.analytic`'s docstring). Write it straight through.
        if _A.checkpoint or _A.train_config:
            logger.info(f"probe_set_name={_A.probe_set_name!r} is analytic (generated with no "
                        f"model); ignoring --checkpoint/--train_config.")
        logger.info(f"Generating analytic probe set {_A.probe_set_name!r} "
                    f"(seed={_A.seed}, n_samples={_A.n_samples})")
        payload = probe_set.build(_A.probe_set, _A.seed, _A.n_samples, _A.batch_size)
        os.makedirs(os.path.dirname(os.path.abspath(_A.out)) or ".", exist_ok=True)
        np.savez(_A.out, **payload)
        n_written = len(payload["sample_id"])
        logger.info(f"Wrote {n_written} analytically-generated samples to {_A.out}")
        return

    if not _A.checkpoint or not _A.train_config:
        raise ValueError("--checkpoint and --train_config are required unless --probe-set-name "
                          "selects an analytic (synthetic_*) probe set.")

    logger.info(f"Resolving probe set {_A.probe_set_name!r} (probe_set={_A.probe_set!r}, "
                f"seed={_A.seed}, n_samples={_A.n_samples})")
    data = probe_set.build(_A.probe_set, _A.seed, _A.n_samples, _A.batch_size)
    if data is None:
        logger.info(f"Probe set {_A.probe_set_name!r} skipped cleanly (no data to extract). Nothing written.")
        sys.exit(0)

    logger.info(f"Loading train config from {_A.train_config}")
    train_cfg = LazyConfig.load(_A.train_config)

    logger.info(f"Building model and loading checkpoint from {_A.checkpoint}")
    model = LazyFactory.build_model(train_cfg, device).eval()
    iteration = CheckpointManager(model=model).load(_A.checkpoint, model_only=True)
    logger.info(f"Checkpoint iteration: {iteration}")

    # A Euclidean CLIPBaseline checkpoint has no .curv/.entailment_cfg/.alpha
    # at all (those are MERU/HyCoCLIP-only) -- handled analytically as the
    # c -> 0 limit rather than requiring an external model class: aperture()
    # divides by sqrt(c) or a curvature-scaled radius, so it is genuinely
    # undefined there, not just "small"; entity_geometry()/downstream
    # saturation.py/violations.py all key off this the same way (NaN aper,
    # aperture_mode="euclidean").
    euclidean = not hasattr(model, "curv")
    project = not euclidean  # see encode_entity()'s docstring for why

    if euclidean:
        cfg = None
        curv64 = torch.tensor(0.0, dtype=torch.float64)
        alpha_visual64 = float("nan")
        alpha_textual64 = float("nan")
        theta_max_ckpt = float("nan")
        meru_global_thresh = float("nan")
        meru_local_thresh = float("nan")
        k_or_rho_min = float("nan")
        theta_max_for_aper = float("nan")
        aperture_mode = "euclidean"
        logger.info("Checkpoint has no .curv -- treating as a Euclidean (CLIPBaseline) model, "
                    "c -> 0 handled analytically (aper -> NaN; encode with project=False, the "
                    "raw un-normalized feature, not L2-normalize).")
    else:
        cfg = model.entailment_cfg  # same source of truth the checkpoint trained under
        curv64 = model.curv.exp().detach().to("cpu", dtype=torch.float64)
        alpha_visual64 = model.visual_alpha.exp().detach().to("cpu", dtype=torch.float64).item()
        alpha_textual64 = model.textual_alpha.exp().detach().to("cpu", dtype=torch.float64).item()

        total_steps = int(train_cfg.train.num_iterations)
        if cfg.aperture.mode == "domain":
            # Use the checkpoint's actual iteration; if it wasn't recoverable
            # (-1), fall back to the schedule's fully-annealed end value rather
            # than silently evaluating at step 0.
            step_for_schedule = iteration if iteration is not None and iteration >= 0 else total_steps
            theta_max_ckpt = theta_max_at(step_for_schedule, total_steps, cfg.aperture)
            meru_global_thresh = float("nan")
            meru_local_thresh = float("nan")
            k_or_rho_min = float(cfg.aperture.rho_min)
        else:
            # meru mode has no single annealed theta_max -- entity-level aper
            # below uses the same "raw, unscaled" convention hycoclip.diagnostics
            # already established (theta_max=1.0), which is a different thing
            # from either fixed pair threshold; report those two separately.
            theta_max_ckpt = float("nan")
            meru_global_thresh = losses.MERU_GLOBAL_THRESH
            meru_local_thresh = losses.MERU_LOCAL_THRESH
            k_or_rho_min = float(cfg.aperture.min_radius)
        theta_max_for_aper = theta_max_ckpt if cfg.aperture.mode == "domain" else 1.0
        aperture_mode = cfg.aperture.mode

    tokenizer = Tokenizer()

    entity_names_present = [name for name in PS.ENTITY_NAMES if name in data.entities]
    assert set(entity_names_present) == set(probe_set.entity_types), (
        f"probe set {_A.probe_set_name!r} declared entity_types={probe_set.entity_types} "
        f"but build() returned entities={sorted(data.entities)}"
    )

    per_entity: dict[str, dict] = {}
    with torch.no_grad():
        for name in entity_names_present:
            batch = data.entities[name]
            n = len(batch.keys)
            logger.info(f"Encoding {name}: {n} samples")
            enc = encode_entity(model, tokenizer, batch, device, _A.batch_size, project=project)
            geo = entity_geometry(enc["feats"], curv64, None if euclidean else cfg.aperture,
                                   theta_max_for_aper, euclidean=euclidean)
            per_entity[name] = {**geo, "token_len": enc["token_len"], "keys": batch.keys}

    # All entity types this probe set declares are assumed to share one
    # common key ordering per "row" (true for grit_native's 1:1 GRIT
    # quadruple, and vacuously true for probe sets with a single entity
    # type like cifar100_hier). This is asserted, not just assumed, so a
    # future probe set that violates it fails loudly here rather than
    # silently misreporting a single global sample_id/sample_key.
    canonical_keys = per_entity[entity_names_present[0]]["keys"]
    for name in entity_names_present[1:]:
        assert per_entity[name]["keys"] == canonical_keys, (
            f"probe set {_A.probe_set_name!r}: entity {name!r}'s keys don't match "
            f"{entity_names_present[0]!r}'s -- extract_embeddings.py's single global "
            f"sample_id/sample_key assumes all declared entity types share one row "
            f"ordering. This probe set violates that; extend the .npz schema before using it."
        )
    n_collected = len(canonical_keys)

    # Stable, sorted sample ids: sort by each sample's own key (stable sort,
    # so any duplicate keys keep their original encounter order), then
    # assign 0..N-1 in that order. Determinism comes from the probe set's
    # own content/build() (its own seed handling), not from this sort.
    order = sorted(range(n_collected), key=lambda i: canonical_keys[i])
    order_t = torch.tensor(order, dtype=torch.int64)
    sample_id = np.arange(n_collected, dtype=np.int64)
    sample_key_sorted = np.array([canonical_keys[i] for i in order], dtype=object)

    npz_payload = {
        "sample_id": sample_id,
        "sample_key": sample_key_sorted,
        "curv": np.float64(curv64.item()),
        "alpha_per_modality": np.array([alpha_visual64, alpha_textual64], dtype=np.float64),
        "alpha_modality_order": np.array(["visual", "textual"], dtype=object),
        "theta_max_at_this_checkpoint": np.float64(theta_max_ckpt),
        "aperture_mode": aperture_mode,
        "K_or_rho_min": np.float64(k_or_rho_min),
        "meru_global_thresh": np.float64(meru_global_thresh),
        "meru_local_thresh": np.float64(meru_local_thresh),
        "checkpoint_iteration": np.int64(iteration),
        "checkpoint_path": _A.checkpoint,
        "train_config_path": _A.train_config,
        "probe_set_name": _A.probe_set_name,
        "probe_set": _A.probe_set or "",
        "seed": np.int64(_A.seed),
        "entity_types_present": np.array(entity_names_present, dtype=object),
    }
    for name in entity_names_present:
        for field in ("spatial", "tangent", "d_geo", "rho_sp", "aper"):
            arr = per_entity[name][field][order_t].numpy().astype(np.float64)
            npz_payload[f"{name}/{field}"] = arr
        npz_payload[f"{name}/token_len"] = per_entity[name]["token_len"][order_t].numpy().astype(np.int64)

    # Pair index arrays for every directed pair this probe set declares.
    # Indices are into each entity type's SORTED (post `order`) array, so
    # they line up with the sample_id convention above -- `order` maps
    # collection-order index -> sorted rank, so pair indices given in
    # collection order (as every probe set's build() emits them) are
    # remapped through the inverse permutation here.
    inverse_order = np.empty(n_collected, dtype=np.int64)
    inverse_order[np.array(order, dtype=np.int64)] = np.arange(n_collected, dtype=np.int64)
    for pt in probe_set.pair_types:
        parent_idx, child_idx = data.pairs[pt.name]
        npz_payload[f"pair/{pt.name}/parent_entity"] = pt.parent_entity
        npz_payload[f"pair/{pt.name}/child_entity"] = pt.child_entity
        npz_payload[f"pair/{pt.name}/parent_idx"] = inverse_order[np.asarray(parent_idx, dtype=np.int64)]
        npz_payload[f"pair/{pt.name}/child_idx"] = inverse_order[np.asarray(child_idx, dtype=np.int64)]

    os.makedirs(os.path.dirname(os.path.abspath(_A.out)) or ".", exist_ok=True)
    np.savez(_A.out, **npz_payload)
    logger.info(f"Wrote {n_collected} samples x {len(entity_names_present)} entity types to {_A.out}")
    logger.info(
        f"aperture_mode={aperture_mode} curv={curv64.item():.6f} "
        f"theta_max_at_this_checkpoint={theta_max_ckpt} K_or_rho_min={k_or_rho_min}"
    )


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
