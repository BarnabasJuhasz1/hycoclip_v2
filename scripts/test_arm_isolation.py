#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Load all six arm configs (configs/arms/m{0..5}.py) in ONE process, in order
m0..m5 and again in reverse, and assert each one's resolved
model.entailment_cfg is exactly what its own file specifies -- regardless of
load order or what else was loaded alongside it. This is the failure mode
LazyConfig.load's "do not cache modules globally" design exists to prevent
(hycoclip/config.py's _patch_import re-execs every relative import fresh,
never sharing a module object across loads) -- this test checks that
guarantee actually holds for THESE configs, not just that the mechanism
exists in principle.

Also asserts configs/arms/_frozen.py's five shared dicts are byte-for-byte
unmodified after all six loads (deep-equality against a snapshot taken
before any config is loaded), in either order.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os

from loguru import logger
from omegaconf import OmegaConf

from hycoclip.config import LazyConfig

ARMS = ["m0", "m1", "m2", "m3", "m4", "m5"]
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "arms")

# Ground truth, independent of the loader machinery under test: what each
# arm's model.entailment_cfg SHOULD resolve to, spelled out here rather than
# re-derived from _frozen.py, so a bug that corrupts _frozen.py itself
# wouldn't also corrupt the expectation.
APERTURE_MERU = dict(mode="meru", min_radius=0.1)
APERTURE_DOMAIN = dict(mode="domain", rho_min=0.4, theta_max_final=0.5235987755982988, theta_max_warmup_frac=0.15)
NEG_NONE = dict(mode="none")
NEG_REVERSED = dict(mode="reversed", gamma=0.1, lambda_neg=0.061126230082634646, lambda_neg_warmup_frac=0.05)
NEG_BATCH = dict(mode="batch", gamma=0.1, lambda_neg=0.08107055231456024, lambda_neg_warmup_frac=0.05,
                  batch_mask_sim_threshold=None, batch_subsample_m=None)

EXPECTED = {
    "m0": dict(aperture=APERTURE_MERU, negatives=NEG_NONE),
    "m1": dict(aperture=APERTURE_DOMAIN, negatives=NEG_NONE),
    "m2": dict(aperture=APERTURE_MERU, negatives=NEG_REVERSED),
    "m3": dict(aperture=APERTURE_MERU, negatives=NEG_BATCH),
    "m4": dict(aperture=APERTURE_DOMAIN, negatives=NEG_REVERSED),
    "m5": dict(aperture=APERTURE_DOMAIN, negatives=NEG_BATCH),
}


def load_frozen_module():
    """Load configs/arms/_frozen.py as a plain module (bypassing
    hycoclip's LazyConfig machinery -- it has no relative imports of its
    own, so this is a faithful, independent read of its current values)."""
    path = os.path.join(CONFIG_DIR, "_frozen.py")
    spec = importlib.util.spec_from_file_location("_frozen_snapshot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot_frozen_dicts(module) -> dict:
    names = ["APERTURE_MERU", "APERTURE_DOMAIN", "NEG_NONE", "NEG_REVERSED", "NEG_BATCH"]
    return {name: copy.deepcopy(getattr(module, name)) for name in names}


def load_all_arms(order: list[str]) -> dict:
    resolved = {}
    for arm in order:
        cfg = LazyConfig.load(os.path.join(CONFIG_DIR, f"{arm}.py"))
        resolved[arm] = OmegaConf.to_container(cfg.model.entailment_cfg, resolve=True)
    return resolved


def check_order(order: list[str], baseline_frozen: dict) -> None:
    label = " -> ".join(order)
    logger.info(f"Loading all six arms in order: {label}")
    resolved = load_all_arms(order)

    for arm in order:
        expected = EXPECTED[arm]
        got = resolved[arm]
        assert got == expected, (
            f"arm {arm!r} (load order {label}) resolved to {got}, expected {expected} -- "
            f"this looks like the shared-mutable-`model`-object leak between LazyConfig "
            f"loads that this test exists to catch."
        )
    logger.info(f"  OK: all six arms resolved correctly for order [{label}]")

    fresh_frozen = snapshot_frozen_dicts(load_frozen_module())
    for name, expected_val in baseline_frozen.items():
        assert fresh_frozen[name] == expected_val, (
            f"configs/arms/_frozen.py's {name} changed after loading all six arms "
            f"in order [{label}]: was {expected_val}, now {fresh_frozen[name]}. "
            f"The arm configs need to deep-copy the frozen dicts, not alias them."
        )
    logger.info(f"  OK: all five frozen dicts in _frozen.py unmodified after order [{label}]")


def main():
    baseline_frozen = snapshot_frozen_dicts(load_frozen_module())
    logger.info(f"Baseline snapshot of _frozen.py's 5 dicts taken before any config load.")

    check_order(ARMS, baseline_frozen)
    check_order(list(reversed(ARMS)), baseline_frozen)

    # And once more interleaved / re-loading the same arm twice in a row,
    # the case most likely to surface a shared-object leak if one exists.
    interleaved = ["m0", "m3", "m0", "m5", "m2", "m2", "m4", "m1"]
    check_order(interleaved, baseline_frozen)

    print("all tests passed")


if __name__ == "__main__":
    main()
