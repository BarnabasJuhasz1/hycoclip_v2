#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Assert that the m0-m5 entailment-ablation configs (configs/arms/m{0..5}.py)
are identical everywhere EXCEPT `model.entailment_cfg` -- the one whitelisted
key path, since that is the injection point these arms exist to vary and is
expected to differ. Also cross-checks each arm against the M0 checkpoint's
own saved config.yaml (a lossy dump of configs/train_hycoclip_vit_b.py,
which is what M0 was actually launched from and is treated as authoritative
here -- see configs/arms/m0.py's docstring).

Compares INSTANTIATED configs (LazyConfig.load + OmegaConf.to_container(...,
resolve=True)), not serialized text: loading the .py configs keeps real
Python objects (e.g. torchvision.transforms.InterpolationMode.BICUBIC stays
an enum, not the string 'BICUBIC' a YAML dump produces), so this catches a
real type/value difference a naive text diff would treat as a match, or
that a lossy YAML round-trip would introduce as a false difference. Enum
values ARE normalized (to their canonical .value) specifically to see past
that YAML round-trip artifact when comparing against M0's saved config.yaml,
per instruction -- not to paper over any other kind of mismatch.

Fails loudly (nonzero exit code, prints every differing key path with both
values) on anything else that has drifted. Meant to run in CI, and as a
pre-flight check before launching any of the m0-m5 training runs.

    python scripts/assert_configs_comparable.py
    python scripts/assert_configs_comparable.py --config-dir configs/arms
    python scripts/assert_configs_comparable.py --saved-config /path/to/config.yaml
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from enum import Enum

from loguru import logger
from omegaconf import OmegaConf
from torchvision.transforms import InterpolationMode

from hycoclip.config import LazyConfig

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--configs", nargs="+", default=None,
    help="Explicit list of arm config paths to compare. Defaults to --config-dir/m*.py.")
_AA("--config-dir", default="configs/arms",
    help="Directory to glob 'm*.py' from when --configs is not given.")
_AA("--saved-config", default="/leonardo_scratch/large/userexternal/astanic0/anja/"
    "checkpoints/backup/training/hycoclip_vanila/config.yaml",
    help="M0's saved config.yaml, used only as a cross-check (not the source "
         "of truth -- see module docstring). Pass '' to skip this check.")
_AA("--ignore-key", action="append", default=[],
    help="Additional dotted key path(s) to exclude from comparison, besides "
         "'model.entailment_cfg'. May be given multiple times.")

WHITELISTED_KEYS = {
    "model.entailment_cfg",
    # M0 was trained before GroundedDatasetTarMapper had a seeded RNG (it drew
    # boxes from Python's unseeded global `random` module) -- M0's saved
    # config.yaml has no such key at all. m0-m5 all carry it now, deliberately.
    "dataset.mapper.seed",
}


def _normalize(value):
    """Canonicalize an InterpolationMode value, whichever form it arrives
    in: a real enum (from loading a .py config), or a stringified NAME (e.g.
    'BICUBIC', what a YAML dump of the enum produces) -- both map to the
    same enum's .value ('bicubic'). Anything else is returned unchanged."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, str):
        for member in InterpolationMode:
            if value == member.name or value == member.value:
                return member.value
    return value


def _flatten(cfg, prefix="", ignored_prefixes=frozenset()) -> dict:
    """Flatten a (nested) OmegaConf/dict/list/plain-object structure to
    {dotpath: normalized_leaf}, pruning any subtree whose dotpath is in
    (or starts with) ignored_prefixes."""
    if prefix in ignored_prefixes:
        return {}
    out = {}
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k), ignored_prefixes))
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            out.update(_flatten(v, f"{prefix}[{i}]", ignored_prefixes))
    else:
        out[prefix] = _normalize(cfg)
    return out


def find_config_paths(_A: argparse.Namespace) -> list[str]:
    if _A.configs:
        return list(_A.configs)
    paths = sorted(glob.glob(os.path.join(_A.config_dir, "m*.py")))
    if not paths:
        raise FileNotFoundError(f"No m*.py configs found under {_A.config_dir!r}.")
    return paths


def _diff(name_a: str, flat_a: dict, name_b: str, flat_b: dict) -> list[str]:
    keys_a, keys_b = set(flat_a), set(flat_b)
    failures = []
    for key in sorted(keys_a - keys_b):
        failures.append(f"  key {key!r} present in {name_a!r} but MISSING from {name_b!r} (value there: {flat_a[key]!r})")
    for key in sorted(keys_b - keys_a):
        failures.append(f"  key {key!r} present in {name_b!r} but MISSING from {name_a!r} (value there: {flat_b[key]!r})")
    for key in sorted(keys_a & keys_b):
        va, vb = flat_a[key], flat_b[key]
        if va != vb:
            failures.append(f"  key {key!r}: {name_a!r} = {va!r}  !=  {name_b!r} = {vb!r}")
    return failures


def assert_configs_comparable(config_paths: list[str], ignored_keys: set[str], saved_config_path: str | None) -> None:
    if len(config_paths) < 2:
        raise ValueError(f"Need at least 2 configs to compare, got {len(config_paths)}.")

    flat = {}
    for path in config_paths:
        cfg = LazyConfig.load(path)
        flat[path] = _flatten(cfg, ignored_prefixes=ignored_keys)

    base_path = config_paths[0]
    all_failures: dict[str, list[str]] = {}
    for path in config_paths[1:]:
        failures = _diff(base_path, flat[base_path], path, flat[path])
        if failures:
            all_failures[f"{base_path} vs {path}"] = failures

    if saved_config_path:
        saved_cfg = LazyConfig.load(saved_config_path)
        # M0's saved config.yaml has no `entailment` concept at all (it
        # predates entailment_cfg) and no `model.entailment_cfg` key --
        # that whole subtree is pruned on both sides, so its absence there
        # is expected, not a failure.
        saved_flat = _flatten(saved_cfg, ignored_prefixes=ignored_keys)
        for path in config_paths:
            failures = _diff(path, flat[path], f"SAVED:{saved_config_path}", saved_flat)
            if failures:
                all_failures[f"{path} vs saved config.yaml"] = failures

    if all_failures:
        n = sum(len(v) for v in all_failures.values())
        logger.error(f"Configs are NOT comparable -- found {n} difference(s) outside {sorted(ignored_keys)}:")
        for comparison, failures in all_failures.items():
            logger.error(f"[{comparison}]")
            for line in failures:
                logger.error(line)
        raise SystemExit(1)

    n_keys = len(flat[base_path])
    logger.info(f"OK: all {len(config_paths)} arm configs are identical outside {sorted(ignored_keys)} ({n_keys} compared keys each).")
    if saved_config_path:
        logger.info(f"OK: every arm also matches M0's saved config.yaml ({saved_config_path}) outside {sorted(ignored_keys)}, enum values normalized.")
    for path in config_paths:
        logger.info(f"  {path}")


def main(_A: argparse.Namespace):
    config_paths = find_config_paths(_A)
    ignored_keys = WHITELISTED_KEYS | set(_A.ignore_key)
    logger.info(f"Comparing {len(config_paths)} arm configs, whitelisting {sorted(ignored_keys)}:")
    for p in config_paths:
        logger.info(f"  {p}")
    saved_config_path = _A.saved_config or None
    if saved_config_path:
        logger.info(f"Cross-checking against M0's saved config: {saved_config_path}")
    assert_configs_comparable(config_paths, ignored_keys, saved_config_path)


if __name__ == "__main__":
    _A = parser.parse_args()
    try:
        main(_A)
    except SystemExit as e:
        sys.exit(e.code)
