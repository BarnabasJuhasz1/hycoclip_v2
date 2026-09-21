#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Number 4 -- Delta_pair / z: for a directed pair type (parent, child), the
simplest possible radial-ordering statistic --

    frac_correct = mean(rho_sp[parent] < rho_sp[child])

(parent, the more general entity, should sit closer to the origin; STRICT
`<`, so a tie counts as 0, not as satisfying the ordering) -- against a
shuffle null and its z-score. APERTURE-FREE (no `aper`, no curvature-scaled
threshold), so it still computes at c -> 0 for a Euclidean CLIP checkpoint.
Works on ANY probe set's `pair/*` entries (real or synthetic) -- no
depth/tree ground truth required, unlike geometry_report/decomposition.py's
Number 5.

Null: each of R draws independently re-pairs every parent with a
UNIFORMLY RANDOM child from the same pool (`child_r[perm]` for a random
permutation `perm` of 0..n-1) -- i.e. parents keep their own slot/marginal
distribution exactly, and the child values are exactly the same multiset,
just reshuffled onto (generally) other parents' slots. Both marginals
(the parent-radius distribution and the child-radius distribution,
separately) are therefore preserved exactly; only the pairing (which child
goes with which parent) is randomized. `delta = frac_correct - null_mean`,
`z = delta / null_std`.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

ENTITY_NAMES = ("full_image", "box_image", "full_text", "box_text")
TEXT_ENTITIES = {"full_text", "box_text"}


def delta_pair_stat(radius: np.ndarray, parent_idx: np.ndarray, child_idx: np.ndarray,
                     R: int = 10000, seed: int = 0) -> dict:
    """`radius` should be u_geo (`sqrt(c)*d_geo`) when the caller cares about
    `median_gap`'s scale (see module docstring: sinh is convex, so a gap in
    u_sp units is inflated relative to the same pair's u_geo gap) -- but
    since sinh is strictly increasing, `frac_correct`/`delta`/`z` (pure
    ordering statistics) are IDENTICAL regardless of whether `radius` here
    is u_geo, u_sp, or raw rho_sp. Only `median_gap` actually depends on
    the choice."""
    radius = np.asarray(radius, dtype=np.float64)
    parent_idx = np.asarray(parent_idx, dtype=np.int64)
    child_idx = np.asarray(child_idx, dtype=np.int64)
    n = len(parent_idx)
    parent_r = radius[parent_idx]
    child_r = radius[child_idx]
    frac_correct = float(np.mean(parent_r < child_r))   # strict < -- a tie counts as 0
    gap = float(np.median(child_r - parent_r))

    rng = np.random.default_rng(seed)
    # R independent permutations of 0..n-1: parent_r keeps its own slot
    # (marginal untouched); child_r is reindexed by the permutation (same
    # multiset of values, marginal untouched) -- only the (parent, child)
    # correspondence is randomized. See module docstring.
    perm = np.argsort(rng.random((R, n)), axis=1)
    child_r_null = child_r[perm]                     # (R, n)
    null = np.mean(parent_r[None, :] < child_r_null, axis=1)
    null_mean, null_std = float(null.mean()), float(null.std(ddof=1))
    delta = frac_correct - null_mean
    z = delta / null_std if null_std > 0 else (float("inf") if delta != 0 else 0.0)
    return {"n": n, "R": R, "frac_correct": frac_correct, "null_mean": null_mean, "null_std": null_std,
            "delta": delta, "z": z, "median_gap": gap}


Z_THRESH = 1.6   # matches the paper's own stated crossing point, and violations.py's Z_DETECT


def length_matched_mask(parent_len: np.ndarray, child_len: np.ndarray, max_diff: int = 3) -> np.ndarray:
    return np.abs(np.asarray(parent_len) - np.asarray(child_len)) <= max_diff


def residualize(radius: np.ndarray, token_len: np.ndarray) -> np.ndarray:
    """OLS residuals of `radius ~ 1 + token_len`, over the FULL entity-type
    array (not just the paired subset) -- one length-correction per entity
    type, applied consistently regardless of which pair a sample
    participates in."""
    radius = np.asarray(radius, dtype=np.float64)
    token_len = np.asarray(token_len, dtype=np.float64)
    X = np.stack([np.ones_like(token_len), token_len], axis=1)
    coef, *_ = np.linalg.lstsq(X, radius, rcond=None)
    return radius - X @ coef


def verdict_line_number4(z: float, delta: float, z_thresh: float = Z_THRESH,
                          null_std: float | None = None, raw_rate: float | None = None) -> str:
    """`null_std == 0` is a DEGENERATE null, not a null result: every
    permutation gives the identical rate because the two entity pools are
    perfectly separated in radius. That is a MODALITY-level fact, not this
    pair type's ordering, and the shuffle test cannot speak to it.

    Sign matters beyond |z| > z_thresh: a NEGATIVE z means the child sits
    systematically CLOSER to the origin than its own parent -- the reverse
    of the intended containment direction, not a detection.
    """
    delta_pp = delta * 100
    if null_std == 0 and raw_rate is not None and raw_rate in (0.0, 1.0):
        return "degenerate: modality separation, not a pair-specific test"
    if z > z_thresh:
        return f"detected (correct direction) (z={z:.2f}, Delta={delta_pp:+.2f} pp)"
    if z < -z_thresh:
        return f"REVERSED (child closer to origin than its parent) (z={z:.2f}, Delta={delta_pp:+.2f} pp)"
    return f"bounded absence (|z|={abs(z):.2f} < {z_thresh})"


def _pair_names(npz) -> list[str]:
    names = []
    for f in npz.files:
        if f.startswith("pair/") and f.endswith("/parent_entity"):
            names.append(f[len("pair/"):-len("/parent_entity")])
    return sorted(names)


def number4_report(npz, R: int = 10000, seed: int = 0, length_controls: bool = False) -> dict:
    out = {}
    for pair_name in _pair_names(npz):
        parent_entity = str(npz[f"pair/{pair_name}/parent_entity"])
        child_entity = str(npz[f"pair/{pair_name}/child_entity"])
        parent_idx = np.asarray(npz[f"pair/{pair_name}/parent_idx"], dtype=np.int64)
        child_idx = np.asarray(npz[f"pair/{pair_name}/child_idx"], dtype=np.int64)
        rho_sp_parent = np.asarray(npz[f"{parent_entity}/rho_sp"], dtype=np.float64)
        rho_sp_child = np.asarray(npz[f"{child_entity}/rho_sp"], dtype=np.float64)
        if parent_entity == child_entity:
            stat = delta_pair_stat(rho_sp_parent, parent_idx, child_idx, R=R, seed=seed)
        else:
            # Different entity types have different rho_sp arrays -- build a
            # single concatenated array so the same index-based null logic
            # (permuting positions 0..n-1) applies uniformly.
            n = len(parent_idx)
            combined = np.concatenate([rho_sp_parent[parent_idx], rho_sp_child[child_idx]])
            local_parent_idx = np.arange(n)
            local_child_idx = np.arange(n, 2 * n)
            stat = delta_pair_stat(combined, local_parent_idx, local_child_idx, R=R, seed=seed)
        stat["parent_entity"] = parent_entity
        stat["child_entity"] = child_entity
        stat["verdict"] = verdict_line_number4(
            stat["z"], stat["delta"], null_std=stat["null_std"], raw_rate=stat["frac_correct"])
        if length_controls and parent_entity == child_entity:
            stat["length_controls"] = _length_controls(
                npz, parent_entity, parent_idx, child_idx, R=R, seed=seed)
        out[pair_name] = stat
    return out


def _length_controls(npz, entity, parent_idx, child_idx, R: int, seed: int) -> dict:
    """The paper's stated sensitivity checks for prompt-length confounding
    (Sec. 3.4): a length-matched subset and a length-residualized radius.
    Only defined for text-text pairs -- token count has no image-side
    counterpart."""
    rho = np.asarray(npz[f"{entity}/rho_sp"], dtype=np.float64)
    tok = np.asarray(npz[f"{entity}/token_len"], dtype=np.int64)
    out = {}
    keep = length_matched_mask(tok[parent_idx], tok[child_idx])
    out["length_matched"] = (
        delta_pair_stat(rho, parent_idx[keep], child_idx[keep], R=R, seed=seed)
        if keep.sum() >= 10 else {"skipped": True, "reason": f"only {int(keep.sum())} length-matched pairs"})
    out["length_residualized"] = delta_pair_stat(
        residualize(rho, tok), parent_idx, child_idx, R=R, seed=seed)
    return out


def build_report(npz, R: int = 10000, seed: int = 0, length_controls: bool = False) -> dict:
    return {"aperture_mode": str(npz["aperture_mode"]),
            "number4": number4_report(npz, R=R, seed=seed, length_controls=length_controls)}


def format_report(report: dict) -> str:
    lines = ["# Number 4 -- shuffle-controlled radial excess (Delta_pair / z, per directed pair type)", ""]
    lines.append(f"aperture_mode={report['aperture_mode']}")
    lines.append("")
    for pair_name, st in report["number4"].items():
        lines.append(
            f"  {pair_name:16s} raw={st['frac_correct']:.4f}  null={st['null_mean']:.4f}+-{st['null_std']:.4f}  "
            f"Delta_pair={st['delta']:+.4f}  z={st['z']:6.2f}  (n={st['n']}, R={st['R']})"
        )
        lines.append(f"  {'':16s} -> {st['verdict']}")
        for name, v in st.get("length_controls", {}).items():
            if v.get("skipped"):
                lines.append(f"  {'':16s}    [{name}] skipped: {v['reason']}")
            else:
                lines.append(f"  {'':16s}    [{name}] Delta_pair={v['delta']:+.4f}  z={v['z']:6.2f}  n={v['n']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="A scripts/extract_embeddings.py output .npz.")
    parser.add_argument("--R", type=int, default=10000, help="Shuffle-null repetitions.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--length-controls", action="store_true",
                        help="Add the length-matched / length-residualized sensitivity checks "
                             "(text-text pairs only).")
    _A = parser.parse_args()
    npz = np.load(_A.npz, allow_pickle=True)
    report = build_report(npz, R=_A.R, seed=_A.seed, length_controls=_A.length_controls)
    print(format_report(report))


if __name__ == "__main__":
    main()
