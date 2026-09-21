#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Registry mapping a probe-set NAME to a loader `scripts/extract_embeddings.py`
can consume, so that script doesn't have to hardcode "GRIT quadruple" as the
only shape of probe data.

Every registered `ProbeSet` declares, up front, which entity types it can
produce (a subset of `ENTITY_NAMES`) and which directed (parent, child) pairs
it supports -- so a caller can skip cleanly (no image entities for a
text-only probe set; no fine/coarse pairs for a probe set with no hierarchy)
instead of writing empty tables.

Direction convention (verified against `hycoclip/models.py` before writing
`grit_native` below -- see the docstring on that registration): parent =
the MORE GENERAL entity, and gets the SMALLER radius; child = the more
specific entity, and must fall inside the parent's entailment cone. Getting
this backwards silently flips every "detected" into an "anti-detected".
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from hycoclip import lorentz as L
from hycoclip import losses
from hycoclip.config import LazyFactory
from hycoclip.data.webdataset_mapper import (
    GroundedDatasetTarMapper,
    ImageTextWebDataset,
    check_parent_keys_raw,
)
from hycoclip.diagnostics import PAIR_TYPES as _MERU_PAIR_TYPES

# The four entity types any probe set may produce. A given probe set need
# only declare a subset (see `ProbeSet.entity_types`).
ENTITY_NAMES: tuple[str, ...] = ("full_image", "box_image", "full_text", "box_text")

# Where frozen (pre-registered) sample-id manifests live -- repo root,
# sibling to scripts/ configs/ docs/, since these are data, not code.
FROZEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "probe_sets_frozen")


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PairType:
    """One directed (parent, child) pair a probe set supports.
    `parent_entity`/`child_entity` are entity-type names (indices into
    `ProbeSetData.entities`), not sample ids -- the actual pairing is given
    by `ProbeSetData.pairs[name] = (parent_idx, child_idx)`."""
    name: str
    parent_entity: str
    child_entity: str


@dataclass(frozen=True)
class ProbeSetBatch:
    """Raw (pre-tokenize, pre-encode) content for one entity type, already
    resolved into final index order (index i is that entity type's sample_id
    i). Exactly one of `images`/`texts` is populated, matching whether this
    entity type is an image or text entity."""
    keys: list[str]
    images: torch.Tensor | None = None   # (N, C, H, W), already through the image_transform
    texts: list[str] | None = None       # raw caption strings, length N

    def __post_init__(self):
        n = len(self.keys)
        assert (self.images is None) != (self.texts is None), (
            "ProbeSetBatch must set exactly one of images/texts"
        )
        content_len = self.images.shape[0] if self.images is not None else len(self.texts)
        assert content_len == n, f"content length {content_len} != len(keys) {n}"


@dataclass(frozen=True)
class ProbeSetData:
    entities: dict[str, ProbeSetBatch]
    pairs: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> (parent_idx, child_idx), indexing into entities[...]


@dataclass(frozen=True)
class ProbeSet:
    name: str
    entity_types: tuple[str, ...]
    pair_types: tuple[PairType, ...]
    # build(probe_set_path, seed, n_samples, batch_size) -> ProbeSetData, or
    # None to signal "cleanly skipped" (only for `requires_path` sets whose
    # path was not supplied). When `analytic=True`, build()'s return type is
    # DIFFERENT: a dict already shaped exactly like scripts/extract_embeddings.py's
    # npz payload (curv, `{entity}/spatial` etc., `pair/*`, ...) -- generated
    # directly with no model/checkpoint/encoder involved at all. See the
    # synthetic_* registrations below and extract_embeddings.py's `analytic`
    # branch, which writes that dict straight to disk instead of running the
    # usual load-checkpoint / encode-content / compute-geometry pipeline.
    build: Callable[..., "ProbeSetData | dict | None"]
    requires_path: bool = True
    notes: str = ""
    analytic: bool = False


_REGISTRY: dict[str, ProbeSet] = {}


def register(probe_set: ProbeSet) -> None:
    if probe_set.name in _REGISTRY:
        raise ValueError(f"Probe set {probe_set.name!r} already registered.")
    _REGISTRY[probe_set.name] = probe_set


def get(name: str) -> ProbeSet:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown probe set {name!r}. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


def _hash_keys(keys: list[str]) -> str:
    canonical = json.dumps(list(keys), separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# grit_native
# --------------------------------------------------------------------------
#
# Direction check against hycoclip/models.py (HyCoCLIP.forward), performed
# before writing this loader, as instructed:
#
#   _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
#   _box_text_aperture = L.half_aperture(box_text_feats, _curv)
#   cross_text_entailment_loss = clamp(_cross_text_angle
#                                       - _local_aperture_thresh * _box_text_aperture, min=0).mean()
#
# `oxy_angle`'s and `half_aperture`'s first argument is the PARENT (the cone
# apex whose aperture is used as the threshold -- see the analogous, explicitly
# commented text_image case two lines above it: "text should entail matching
# image", `_angle = oxy_angle(text_feats, image_feats, _curv)`,
# `_aperture = half_aperture(text_feats, ...)`, i.e. parent=text is the FIRST
# argument to both calls). So for cross_text: parent = box_text_feats,
# child = text_feats. This is exactly "parent = BOX caption, child = FULL
# caption", CONFIRMED matching the direction requested here -- box is the
# more general entity, and per the entailment-cone construction (parent =
# cone apex, contains all its children) that means box gets the smaller
# radius. No mismatch to report; proceeding.
#
# The full quadruple GRIT naturally produces is 1:1 per real sample (one
# full_image/box_image/full_text/box_text per drawn box), so all four of the
# canonical HyCoCLIP pairs (`hycoclip.diagnostics.PAIR_TYPES`) are exposed
# here, not just the one this task asked about -- they cost nothing extra
# since the same forward pass already produces all four entity types, and
# they reuse the *exact* PAIR_TYPES the real loss/diagnostics code defines
# (translated to this module's full_image/box_image/full_text/box_text
# naming) rather than a hand-copied duplicate, so there is no way for this
# file's pair directions to silently drift from the real ones.

_DIAG_TO_PROBE_ENTITY = {"image": "full_image", "image_box": "box_image", "text": "full_text", "text_box": "box_text"}
GRIT_NATIVE_PAIR_TYPES = tuple(
    PairType(name, _DIAG_TO_PROBE_ENTITY[parent_key], _DIAG_TO_PROBE_ENTITY[child_key])
    for name, parent_key, child_key, _thresh_field in _MERU_PAIR_TYPES
)


def _has_at_least_one_box(sample: dict) -> bool:
    """`check_parent_keys_raw` returns True vacuously when numparents.txt=="0"
    (its per-box loop never runs) -- grit_native additionally requires at
    least one real box, per spec."""
    if not check_parent_keys_raw(sample):
        return False
    try:
        return int(sample["numparents.txt"].decode().strip()) >= 1
    except (ValueError, UnicodeDecodeError, AttributeError, KeyError):
        return False


def _resolve_grit_native(probe_set_path: str, seed: int, n_samples: int, batch_size: int, keys_only: bool = False):
    """Runs the real (deterministic) GRIT loading pipeline -- same mapper,
    same buffer_size=0/no-shuffle settings `scripts/extract_embeddings.py`
    already used -- and returns (rows, sorted_keys), where `rows` is a list
    of per-sample dicts sorted by "__key__" (stable sort).

    `keys_only=True` (used by `freeze_grit_native`, which never needs pixel
    data) drops the decoded image tensors immediately instead of
    accumulating all n_samples of them -- at n_samples=5000 the full image +
    box_image tensors alone are several GB, enough to get the process
    OOM-killed (observed: exit 137) well before the loop finishes. Each
    batch is still decoded in full (the mapper has no cheaper path), but
    only held transiently, one batch at a time."""
    dataset = ImageTextWebDataset(
        tarfiles=probe_set_path,
        mapper=GroundedDatasetTarMapper(seed=seed),
        buffer_size=0,
        infinite_stream=False,
        seed=seed,
        sample_filter=_has_at_least_one_box,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=0, collate_fn=LazyFactory.safe_collate,
    )

    rows: list[dict] = []
    for batch in loader:
        if len(rows) >= n_samples:
            break
        take = min(n_samples - len(rows), batch["image"].shape[0])
        for i in range(take):
            if keys_only:
                rows.append({"__key__": batch["__key__"][i]})
            else:
                rows.append({
                    "__key__": batch["__key__"][i],
                    "image": batch["image"][i],
                    "box_image": batch["box_image"][i],
                    "text": batch["text"][i],
                    "box_text": batch["box_text"][i],
                })

    if len(rows) < n_samples:
        logger.warning(
            f"grit_native: probe set {probe_set_path!r} exhausted after {len(rows)} samples "
            f"(requested {n_samples})."
        )

    rows_sorted = sorted(rows, key=lambda r: r["__key__"])
    sorted_keys = [r["__key__"] for r in rows_sorted]
    return rows_sorted, sorted_keys


def _freeze_path(manifest_name: str) -> str:
    return os.path.join(FROZEN_DIR, f"{manifest_name}.json")


def freeze_grit_native(probe_set_path: str, seed: int, n_samples: int, batch_size: int = 32,
                        out_path: str | None = None, manifest_name: str = "grit_native") -> str:
    """Resolves grit_native's sample ids under (probe_set_path, seed,
    n_samples) and writes the pre-registration manifest. Run this ONCE,
    deliberately, before using grit_native for any measurement; commit the
    resulting JSON. `build()` below refuses to run without a matching,
    hash-verified manifest already on disk.

    `manifest_name` selects which frozen file this writes to -- "grit_native"
    (the full, current n) vs "grit_native_smoke" (the small, fast n kept for
    quick tests; see the two registrations below). They are independent,
    separately-committed manifests, not versions of one another."""
    probe_set_path = os.path.abspath(probe_set_path)
    _rows, sorted_keys = _resolve_grit_native(probe_set_path, seed, n_samples, batch_size, keys_only=True)
    out_path = out_path or _freeze_path(manifest_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    manifest = {
        "probe_set": manifest_name,
        "probe_set_path": probe_set_path,
        "seed": seed,
        "n_samples": n_samples,
        "sample_keys": sorted_keys,
        "sha256": _hash_keys(sorted_keys),
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Froze {len(sorted_keys)} {manifest_name} sample ids to {out_path} (sha256={manifest['sha256'][:12]}...)")
    return out_path


def _verify_grit_native_freeze(probe_set_path: str, seed: int, n_samples: int, resolved_keys: list[str],
                                manifest_name: str = "grit_native") -> None:
    probe_set_path = os.path.abspath(probe_set_path)
    freeze_path = _freeze_path(manifest_name)
    if not os.path.exists(freeze_path):
        raise FileNotFoundError(
            f"{manifest_name} has no frozen id manifest at {freeze_path}. It requires a "
            f"pre-registered freeze before use -- run once:\n"
            f"  python -m hycoclip.probe_sets freeze {manifest_name} --probe-set {probe_set_path!r} "
            f"--seed {seed} --n-samples {n_samples}\n"
            f"then commit the resulting JSON and re-run. Refusing to silently proceed unfrozen."
        )
    with open(freeze_path) as f:
        frozen = json.load(f)

    called_with = (probe_set_path, seed, n_samples)
    frozen_with = (frozen["probe_set_path"], frozen["seed"], frozen["n_samples"])
    if called_with != frozen_with:
        raise ValueError(
            f"{manifest_name} was called with (probe_set={probe_set_path!r}, seed={seed}, "
            f"n_samples={n_samples}) but the frozen manifest at {freeze_path} was built for "
            f"(probe_set={frozen_with[0]!r}, seed={frozen_with[1]}, n_samples={frozen_with[2]}). "
            f"Match the frozen call, or re-freeze deliberately -- not auto-resolved."
        )

    resolved_hash = _hash_keys(resolved_keys)
    if resolved_hash != frozen["sha256"] or list(resolved_keys) != list(frozen["sample_keys"]):
        raise RuntimeError(
            f"{manifest_name}'s resolved sample ids do not match the frozen manifest ({freeze_path}): "
            f"expected sha256={frozen['sha256']}, got sha256={resolved_hash}. The underlying TAR "
            f"data, the box-draw RNG, or the shard read order has changed since freezing -- "
            f"refusing to silently resubset. Re-freeze deliberately if this drift is expected."
        )


def _make_grit_native_build(manifest_name: str) -> Callable[..., ProbeSetData]:
    def _build(probe_set: str | None, seed: int, n_samples: int, batch_size: int = 32) -> ProbeSetData:
        if not probe_set:
            raise ValueError(f"{manifest_name} requires --probe-set (a GRIT TAR path/glob).")
        rows, sorted_keys = _resolve_grit_native(probe_set, seed, n_samples, batch_size)
        _verify_grit_native_freeze(probe_set, seed, n_samples, sorted_keys, manifest_name=manifest_name)

        entities = {
            "full_image": ProbeSetBatch(keys=sorted_keys, images=torch.stack([r["image"] for r in rows])),
            "box_image": ProbeSetBatch(keys=sorted_keys, images=torch.stack([r["box_image"] for r in rows])),
            "full_text": ProbeSetBatch(keys=sorted_keys, texts=[r["text"] for r in rows]),
            "box_text": ProbeSetBatch(keys=sorted_keys, texts=[r["box_text"] for r in rows]),
        }
        n = len(rows)
        pairs = {pt.name: (np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)) for pt in GRIT_NATIVE_PAIR_TYPES}
        return ProbeSetData(entities=entities, pairs=pairs)

    return _build


register(ProbeSet(
    name="grit_native",
    entity_types=ENTITY_NAMES,
    pair_types=GRIT_NATIVE_PAIR_TYPES,
    build=_make_grit_native_build("grit_native"),
    requires_path=True,
    notes="GRIT samples with >=1 box; exactly one box drawn per sample under --seed. Frozen at "
          "n=5000 (see probe_sets_frozen/grit_native.json) -- build() fails loudly rather than "
          "resubsetting if the resolved ids drift. Use grit_native_smoke for fast tests.",
))
register(ProbeSet(
    name="grit_native_smoke",
    entity_types=ENTITY_NAMES,
    pair_types=GRIT_NATIVE_PAIR_TYPES,
    build=_make_grit_native_build("grit_native_smoke"),
    requires_path=True,
    notes="Identical to grit_native, but frozen at a small n=24 (see "
          "probe_sets_frozen/grit_native_smoke.json) -- for fast tests/CI, not for reporting "
          "numbers. An INDEPENDENT frozen manifest, not a subset of grit_native's.",
))
register(ProbeSet(
    name="grit_native_1k",
    entity_types=ENTITY_NAMES,
    pair_types=GRIT_NATIVE_PAIR_TYPES,
    build=_make_grit_native_build("grit_native_1k"),
    requires_path=True,
    notes="Identical to grit_native, but frozen at n=1000 (see "
          "probe_sets_frozen/grit_native_1k.json) -- fixed comparison size for cross-arm "
          "reports. An INDEPENDENT frozen manifest, not a subset of grit_native's or "
          "grit_native_smoke's.",
))


# --------------------------------------------------------------------------
# cifar100_hier
# --------------------------------------------------------------------------
#
# Official CIFAR-100 coarse (20) -> fine (100) label hierarchy (Krizhevsky,
# https://www.cs.toronto.edu/~kriz/cifar.html). Hardcoded, no torchvision
# download, no images -- text-only, so only "full_text" embeddings result.
# 100 directed pairs, one per fine label, parent = that fine label's coarse
# prompt, child = the fine prompt itself.

CIFAR100_HIERARCHY: dict[str, list[str]] = {
    "aquatic_mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household_furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_man-made_outdoor_things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large_natural_outdoor_scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large_omnivores_and_herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium-sized_mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect_invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small_mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles_1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles_2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}
assert len(CIFAR100_HIERARCHY) == 20 and sum(len(v) for v in CIFAR100_HIERARCHY.values()) == 100, (
    "CIFAR100_HIERARCHY must be exactly 20 coarse x 5 fine = 100 labels"
)

_CIFAR100_PROMPT_TEMPLATE = "a photo of a {label}."


def _cifar100_prompt(label: str) -> str:
    return _CIFAR100_PROMPT_TEMPLATE.format(label=label.replace("_", " "))


def _build_cifar100_hier(probe_set: str | None, seed: int, n_samples: int, batch_size: int = 32) -> ProbeSetData:
    # No randomness and no external data -- seed/n_samples/batch_size/probe_set
    # are accepted for interface compatibility with the other probe sets and
    # otherwise ignored (deliberately: this probe set's whole point is a
    # fixed, fully-enumerated 100-pair hierarchy, not a sampled subset).
    if probe_set:
        logger.info(f"cifar100_hier ignores --probe-set ({probe_set!r}); it is fully hardcoded.")
    if n_samples < 120:
        logger.info(f"cifar100_hier always emits all 120 texts (20 coarse + 100 fine); ignoring --n-samples={n_samples}.")

    keys: list[str] = []
    texts: list[str] = []
    key_to_idx: dict[str, int] = {}
    for coarse, fines in CIFAR100_HIERARCHY.items():
        coarse_key = f"coarse:{coarse}"
        keys.append(coarse_key)
        texts.append(_cifar100_prompt(coarse))
        for fine in fines:
            fine_key = f"fine:{fine}"
            keys.append(fine_key)
            texts.append(_cifar100_prompt(fine))

    order = sorted(range(len(keys)), key=lambda i: keys[i])
    sorted_keys = [keys[i] for i in order]
    sorted_texts = [texts[i] for i in order]
    key_to_idx = {k: i for i, k in enumerate(sorted_keys)}

    parent_idx, child_idx = [], []
    for coarse, fines in CIFAR100_HIERARCHY.items():
        p = key_to_idx[f"coarse:{coarse}"]
        for fine in fines:
            parent_idx.append(p)
            child_idx.append(key_to_idx[f"fine:{fine}"])
    assert len(parent_idx) == 100

    entities = {"full_text": ProbeSetBatch(keys=sorted_keys, texts=sorted_texts)}
    pairs = {"coarse_entails_fine": (np.array(parent_idx, dtype=np.int64), np.array(child_idx, dtype=np.int64))}
    return ProbeSetData(entities=entities, pairs=pairs)


register(ProbeSet(
    name="cifar100_hier",
    entity_types=("full_text",),
    pair_types=(PairType("coarse_entails_fine", "full_text", "full_text"),),
    build=_build_cifar100_hier,
    requires_path=False,
    notes="100 CIFAR-100 fine labels + 20 coarse superclasses, hardcoded (no download, no "
          "images). Text-only. 100 directed pairs, parent=coarse prompt, child=fine prompt.",
))


# --------------------------------------------------------------------------
# imagenet_val_500 / coco_val_500 (optional, comparability to paper Tables 8/9)
# --------------------------------------------------------------------------
#
# Guarded behind a path argument: if `probe_set` is falsy, build() returns
# None and the caller is expected to skip cleanly rather than error. If a
# path IS given, this raises NotImplementedError rather than guessing at a
# directory layout -- ImageNet-val and COCO-val each have several common
# on-disk conventions and inventing one silently risks a wrong-but-plausible
# probe set. Not required for any of the five numbers this ablation cares
# about; wire up the real loader when/if these are actually needed.

def _build_imagenet_val_500(probe_set: str | None, seed: int, n_samples: int, batch_size: int = 32):
    if not probe_set:
        logger.info("imagenet_val_500: no path given, skipping (not required for the five numbers).")
        return None
    raise NotImplementedError(
        "imagenet_val_500 loader is not implemented yet -- only guarded (skips cleanly with "
        "no path). Wire up a real ImageNet-val loader here before passing --probe-set for it."
    )


def _build_coco_val_500(probe_set: str | None, seed: int, n_samples: int, batch_size: int = 32):
    if not probe_set:
        logger.info("coco_val_500: no path given, skipping (not required for the five numbers).")
        return None
    raise NotImplementedError(
        "coco_val_500 loader is not implemented yet -- only guarded (skips cleanly with no "
        "path). Wire up a real COCO-val loader here before passing --probe-set for it."
    )


register(ProbeSet(
    name="imagenet_val_500",
    entity_types=("full_image", "full_text"),
    pair_types=(),
    build=_build_imagenet_val_500,
    requires_path=True,
    notes="Optional; comparability to the paper's Table 8/9, not required for the five "
          "numbers. Loader not yet implemented -- currently only the path-guard exists.",
))
register(ProbeSet(
    name="coco_val_500",
    entity_types=("full_image", "full_text"),
    pair_types=(),
    build=_build_coco_val_500,
    requires_path=True,
    notes="Optional; comparability to the paper's Table 8/9, not required for the five "
          "numbers. Loader not yet implemented -- currently only the path-guard exists.",
))


# --------------------------------------------------------------------------
# synthetic_planted / synthetic_shuffled_radius / synthetic_shuffled_angle
# --------------------------------------------------------------------------
#
# The ground-truth controls: an uncontrolled diagnostic cannot distinguish
# signal from its own noise floor, so every geometry_report/ number that
# claims to detect hierarchy structure must first be shown to fire on data
# where the hierarchy is planted BY CONSTRUCTION, and to collapse when the
# specific structure it claims to measure is destroyed (radius permuted, or
# angle permuted) while the OTHER structure survives untouched. See
# scripts/test_geometry_report_decomposition.py for exactly this check
# (geometry_report/directed.py's Number 4, decomposition.py's Number 5, and
# supplementary.py's radial_depth_regression/cosine_taxonomy_correlation).
#
# Generated analytically -- no model, no checkpoint, no encoder. `build()`
# for these three returns a dict already shaped like
# scripts/extract_embeddings.py's npz payload (see `ProbeSet.analytic`
# above), computed here using the REAL `hycoclip.lorentz.exp_map0`/
# `hycoclip.losses.aperture` (so saturation.py/violations.py, which also
# only read the .npz, work unmodified on synthetic data too -- not just the
# new radial/angular statistics this task is about).
#
# Construction: a "random recursive tree" (node i>=1 attaches to a uniformly
# random EXISTING node in 0..i-1 -- Callaway et al.'s standard construction),
# giving a natural, un-fixed-branching-factor spread of tree depths from
# n_samples-1 edges. Every node gets:
#   - a tangent-space DIRECTION: the root's is a random unit vector; every
#     other node's is its parent's direction plus a small Gaussian
#     perturbation, renormalized -- so true siblings (same immediate parent)
#     stay close in angle, while unrelated branches drift apart. This is the
#     PLANTED ANGULAR structure.
#   - a tangent-space RADIUS: `base + per_depth*depth + noise`, i.e. radius
#     increases (monotonically, up to noise) with tree depth -- root
#     general/near-origin, leaves specific/far. This is the PLANTED RADIAL
#     structure.
# `tangent = direction * radius`; `spatial = exp_map0(tangent, curv)` (curv
# fixed at a representative real value, matching a trained arm's regime, not
# 0 or 1 -- `SYNTHETIC_CURV` below). Directed pairs are the tree's own
# edges (parent -> child).
#
# The two "destroyed" variants keep EVERYTHING else about the planted
# geometry identical (same tree, same seed, same per-node radius/direction
# MULTISETS) and only permute the mapping of one of the two ingredients:
#   synthetic_shuffled_radius: radii permuted across ALL nodes (i.e. across
#       depth levels, not within one) -- destroys the depth->radius relation
#       while every node keeps its planted direction, so sibling-closeness
#       (angular structure) survives exactly.
#   synthetic_shuffled_angle: directions permuted across ALL nodes --
#       destroys sibling-closeness while every node keeps its planted
#       (depth-graded) radius, so the radial hierarchy survives exactly.

SYNTHETIC_DIM = 32
SYNTHETIC_CURV = 0.1              # representative of a real trained arm's curvature regime
SYNTHETIC_RADIUS_BASE = 0.3
SYNTHETIC_RADIUS_PER_DEPTH = 0.35
SYNTHETIC_RADIUS_NOISE = 0.03
SYNTHETIC_ANGLE_NOISE = 0.10       # tuned so R^2_cos (geometry_report/decomposition.py's Number 5)
                                    # is substantial (~0.58 at n=200, seed=0) -- a control where
                                    # cosine explains ~9% (the original 0.25) cannot test an
                                    # "increment beyond cosine" statistic; see that module's tests.
SYNTHETIC_APERTURE_CFG = {"mode": "meru", "min_radius": 0.1}   # M0-like defaults, so aper is meaningful
SYNTHETIC_ENTITY = "full_image"   # single generic entity slot; see module note below
SYNTHETIC_PAIR_NAME = "parent_child"
SYNTHETIC_MIN_NODES = 8


def _random_unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v)


def _random_recursive_tree(n_nodes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """parent[0] = -1 (root); parent[i] (i>=1) = a uniformly random existing
    node in 0..i-1. Returns (parent, depth), both int64 arrays of length
    n_nodes."""
    parent = np.full(n_nodes, -1, dtype=np.int64)
    for i in range(1, n_nodes):
        parent[i] = rng.integers(0, i)
    depth = np.zeros(n_nodes, dtype=np.int64)
    for i in range(1, n_nodes):
        depth[i] = depth[parent[i]] + 1
    return parent, depth


def _planted_tree_geometry(n_nodes: int, dim: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    parent, depth = _random_recursive_tree(n_nodes, rng)

    direction = np.zeros((n_nodes, dim), dtype=np.float64)
    direction[0] = _random_unit_vector(rng, dim)
    for i in range(1, n_nodes):
        v = direction[parent[i]] + rng.normal(0.0, SYNTHETIC_ANGLE_NOISE, size=dim)
        direction[i] = v / np.linalg.norm(v)

    radius = (
        SYNTHETIC_RADIUS_BASE
        + SYNTHETIC_RADIUS_PER_DEPTH * depth.astype(np.float64)
        + rng.normal(0.0, SYNTHETIC_RADIUS_NOISE, size=n_nodes)
    )
    radius = np.clip(radius, 1e-3, None)

    return {"parent": parent, "depth": depth, "direction": direction, "radius": radius}


def _independent_sibling_directions(n_nodes: int, dim: int, seed: int) -> np.ndarray:
    """Direction assignment with REAL angular clustering structure (true
    sibling-closeness, exactly like `_planted_tree_geometry`'s own
    direction construction) -- but generated from a SEPARATE random
    recursive tree, independent of (and uncorrelated with) the real
    depth/ancestry tree that drives radius and `d_tree`. Used by the
    "planted_orthogonal" variant: cosine similarity has genuine structure
    (not just white noise), but that structure is a "random sibling
    grouping" carrying ~no information about the real tree distance, so
    any d_tree variance explained must come from the radial term instead.
    This is the intended contrast to "planted", where BOTH radius and
    angle are graded by the SAME real tree and so are redundant with each
    other (see SYNTHETIC_ANGLE_NOISE's docstring note) -- "planted"
    therefore cannot show what Delta_R2_norm looks like when the two
    terms are NOT redundant, which is what geometry_report/decomposition.py's
    Number 5 is actually designed to detect."""
    rng = np.random.default_rng(seed)
    fake_parent, _ = _random_recursive_tree(n_nodes, rng)
    direction = np.zeros((n_nodes, dim), dtype=np.float64)
    direction[0] = _random_unit_vector(rng, dim)
    for i in range(1, n_nodes):
        v = direction[fake_parent[i]] + rng.normal(0.0, SYNTHETIC_ANGLE_NOISE, size=dim)
        direction[i] = v / np.linalg.norm(v)
    return direction


def _apply_variant(geometry: dict, variant: str, seed: int) -> dict:
    g = dict(geometry)
    rng = np.random.default_rng(seed + 1)  # offset from the base seed, deterministic given (seed, variant)
    n = len(g["depth"])
    if variant == "planted":
        pass
    elif variant == "shuffled_radius":
        g["radius"] = g["radius"][rng.permutation(n)]
    elif variant == "shuffled_angle":
        g["direction"] = g["direction"][rng.permutation(n)]
    elif variant == "planted_orthogonal":
        # radius UNCHANGED (still graded by the real depth); direction
        # replaced by an independent random tree's sibling structure --
        # see `_independent_sibling_directions`'s docstring.
        g["direction"] = _independent_sibling_directions(n, g["direction"].shape[1], seed + 2000)
    else:
        raise ValueError(f"Unknown synthetic variant: {variant!r}")
    return g


def _build_synthetic(variant: str) -> Callable[..., dict]:
    def _build(probe_set: str | None, seed: int, n_samples: int, batch_size: int = 32) -> dict:
        if probe_set:
            logger.info(f"synthetic_{variant} ignores --probe-set ({probe_set!r}); it is generated analytically.")
        n_nodes = max(SYNTHETIC_MIN_NODES, n_samples)

        geometry = _planted_tree_geometry(n_nodes, SYNTHETIC_DIM, seed)
        geometry = _apply_variant(geometry, variant, seed)

        tangent = torch.as_tensor(geometry["direction"] * geometry["radius"][:, None], dtype=torch.float64)
        curv_t = torch.tensor(SYNTHETIC_CURV, dtype=torch.float64)
        spatial = L.exp_map0(tangent, curv_t)
        d_geo = tangent.norm(dim=-1)
        rho_sp = spatial.norm(dim=-1)
        aperture_cfg = OmegaConf.create(SYNTHETIC_APERTURE_CFG)
        aper = losses.aperture(spatial, curv_t, aperture_cfg, 1.0)

        has_parent = geometry["parent"] >= 0
        child_idx = np.nonzero(has_parent)[0].astype(np.int64)
        parent_idx = geometry["parent"][has_parent].astype(np.int64)

        payload = {
            "sample_id": np.arange(n_nodes, dtype=np.int64),
            "sample_key": np.array([f"synthetic_{variant}_{i:06d}" for i in range(n_nodes)], dtype=object),
            "curv": np.float64(SYNTHETIC_CURV),
            "alpha_per_modality": np.array([0.0, 0.0], dtype=np.float64),
            "alpha_modality_order": np.array(["visual", "textual"], dtype=object),
            "theta_max_at_this_checkpoint": np.float64(float("nan")),
            "aperture_mode": "meru",
            "K_or_rho_min": np.float64(SYNTHETIC_APERTURE_CFG["min_radius"]),
            "meru_global_thresh": np.float64(losses.MERU_GLOBAL_THRESH),
            "meru_local_thresh": np.float64(losses.MERU_LOCAL_THRESH),
            "checkpoint_iteration": np.int64(-1),
            "checkpoint_path": "",
            "train_config_path": "",
            "probe_set_name": f"synthetic_{variant}",
            "probe_set": "",
            "seed": np.int64(seed),
            "entity_types_present": np.array([SYNTHETIC_ENTITY], dtype=object),
            # Ground truth, read by geometry_report/decomposition.py's
            # Number 5 and supplementary.py's radial_depth_regression/
            # cosine_taxonomy_correlation -- nothing else (every other
            # geometry_report module ignores these two keys and still works,
            # since the rest of the schema matches a real extraction exactly).
            "synthetic_tree_depth": geometry["depth"].astype(np.int64),
            "synthetic_tree_parent": geometry["parent"].astype(np.int64),
        }
        for field_name, arr in (("spatial", spatial), ("tangent", tangent), ("d_geo", d_geo),
                                 ("rho_sp", rho_sp), ("aper", aper)):
            payload[f"{SYNTHETIC_ENTITY}/{field_name}"] = arr.numpy().astype(np.float64)
        payload[f"{SYNTHETIC_ENTITY}/token_len"] = -np.ones(n_nodes, dtype=np.int64)

        payload[f"pair/{SYNTHETIC_PAIR_NAME}/parent_entity"] = SYNTHETIC_ENTITY
        payload[f"pair/{SYNTHETIC_PAIR_NAME}/child_entity"] = SYNTHETIC_ENTITY
        payload[f"pair/{SYNTHETIC_PAIR_NAME}/parent_idx"] = parent_idx
        payload[f"pair/{SYNTHETIC_PAIR_NAME}/child_idx"] = child_idx

        return payload

    return _build


for _variant in ("planted", "shuffled_radius", "shuffled_angle", "planted_orthogonal"):
    register(ProbeSet(
        name=f"synthetic_{_variant}",
        entity_types=(SYNTHETIC_ENTITY,),
        pair_types=(PairType(SYNTHETIC_PAIR_NAME, SYNTHETIC_ENTITY, SYNTHETIC_ENTITY),),
        build=_build_synthetic(_variant),
        requires_path=False,
        analytic=True,
        notes=(
            "Analytically generated ground-truth control (ignores --checkpoint entirely -- "
            "see extract_embeddings.py's `analytic` branch): a random recursive tree with "
            + {
                "planted": "both a planted radial hierarchy (radius graded by depth) AND planted "
                           "angular structure (siblings close in angle) -- REDUNDANT with each "
                           "other, since both are graded by the SAME real tree; see "
                           "'planted_orthogonal' for the non-redundant case.",
                "shuffled_radius": "planted angular structure intact, but radii permuted across "
                                    "depth levels -- the radial hierarchy is destroyed.",
                "shuffled_angle": "planted radial hierarchy intact, but angles (directions) "
                                   "permuted -- the angular sibling structure is destroyed.",
                "planted_orthogonal": "planted radial hierarchy intact (radius graded by the real "
                                       "depth), but angles (directions) come from an INDEPENDENT "
                                       "random tree's sibling structure -- real angular clustering "
                                       "exists, but it carries ~no information about the real tree "
                                       "distance, so radius and cosine are NOT redundant here.",
            }[_variant]
        ),
    ))
del _variant


# --------------------------------------------------------------------------
# CLI: freezing manifests
# --------------------------------------------------------------------------

def _main():
    import argparse
    parser = argparse.ArgumentParser(description="Freeze a probe set's resolved sample-id manifest.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze_p = sub.add_parser("freeze", help="Resolve and freeze a probe set's sample ids.")
    freeze_p.add_argument("name", choices=["grit_native", "grit_native_smoke", "grit_native_1k"],
                           help="Which manifest to (re-)freeze -- these are independent, "
                                "separately-committed manifests (grit_native_smoke is NOT a "
                                "subset of grit_native), not different names for the same file.")
    freeze_p.add_argument("--probe-set", required=True)
    freeze_p.add_argument("--seed", type=int, default=0)
    freeze_p.add_argument("--n-samples", type=int, required=True)
    freeze_p.add_argument("--batch-size", type=int, default=32)
    freeze_p.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.cmd == "freeze":
        freeze_grit_native(args.probe_set, args.seed, args.n_samples, args.batch_size, args.out,
                            manifest_name=args.name)


if __name__ == "__main__":
    _main()
