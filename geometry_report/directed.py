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
    #
    # Built in CHUNKS: the whole (R, n) permutation matrix is R*n*8 bytes twice
    # over (random draw + argsort), which is ~800 MB at R=10000, n=5000 and gets
    # the process OOM-killed. Only the per-permutation MEAN is needed, so the
    # chunked form is numerically identical -- same rng, same draw order -- while
    # capping peak memory at CHUNK*n. This is what lets the probe scale with n.
    null = np.empty(R, dtype=np.float64)
    chunk = max(1, min(R, int(2e7 // max(n, 1))))    # ~20M elements per chunk
    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        perm = np.argsort(rng.random((hi - lo, n)), axis=1)
        null[lo:hi] = np.mean(parent_r[None, :] < child_r[perm], axis=1)
    null_mean, null_std = float(null.mean()), float(null.std(ddof=1))
    delta = frac_correct - null_mean
    z = delta / null_std if null_std > 0 else (float("inf") if delta != 0 else 0.0)
    return {"n": n, "R": R, "frac_correct": frac_correct, "null_mean": null_mean, "null_std": null_std,
            "delta": delta, "z": z, "median_gap": gap}


Z_THRESH = 1.6   # matches the paper's own stated crossing point, and violations.py's Z_DETECT


def simulate_mde(null_mean: float, null_std: float, n: int, z_thresh: float = Z_THRESH,
                  power_target: float = 0.8, n_sims: int = 4000, seed: int = 0) -> dict:
    """Monte Carlo minimum detectable effect at sample size n: the smallest
    true ordering-rate increment `delta` (added on top of the null's own
    rate) such that n independent Bernoulli(null_mean + delta) pair-outcomes
    give |z| > z_thresh (z computed against the ALREADY-MEASURED null_mean/
    null_std -- the real permutation null, not a re-derived one) in at least
    `power_target` of `n_sims` simulated replicates.

    Modeling assumption, stated plainly: this treats each pair's ordering
    outcome as an independent Bernoulli draw and reuses the empirical
    permutation null's std as the alternative distribution's std too (the
    standard simplification in a proportion-test power calculation) --
    it is NOT re-deriving a fresh permutation null per replicate (that would
    require n independent probe-pair pools per simulated dataset, which
    doesn't exist here). Reported as what it is: a simulated, not
    closed-form, power calculation, under this stated approximation.

    Returns {"mde": ..., "achievable": bool, "power_at_mde"|"power_at_max": ...}.
    `achievable=False` if even delta -> 1-null_mean (every remaining pair
    forced correct) can't reach power_target at this n.
    """
    rng = np.random.default_rng(seed)

    def power_at(delta: float) -> float:
        p_alt = min(1.0, max(0.0, null_mean + delta))
        draws = rng.random((n_sims, n)) < p_alt
        frac = draws.mean(axis=1)
        z = (frac - null_mean) / null_std
        return float(np.mean(np.abs(z) > z_thresh))

    hi = 1.0 - null_mean
    if power_at(hi) < power_target:
        return {"mde": float("nan"), "achievable": False, "power_at_max": power_at(hi)}
    lo = 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if power_at(mid) >= power_target:
            hi = mid
        else:
            lo = mid
    return {"mde": hi, "achievable": True, "power_at_mde": power_at(hi), "z_thresh": z_thresh,
            "power_target": power_target, "n": n}


def plant_mde(parent_r: np.ndarray, child_r: np.ndarray, null_mean: float, null_std: float,
              observed_delta: float, z_thresh: float = Z_THRESH, power_target: float = 0.8,
              n_replicates: int = 1000, seed: int = 0) -> dict:
    """Minimum detectable effect MAGNITUDE, planted into the REAL (clustered)
    radii -- NOT `simulate_mde`'s independent-Bernoulli-per-pair model,
    which is wrong here: cifar100_hier's 100 pairs share only 20 distinct
    coarse parent radii (5 children each), and grit_native's pairs share
    box parents -- treating each pair as an independent Bernoulli draw
    ignores that clustering and understates the true sampling variance
    (overstates power, understates MDE).

    For a candidate shift magnitude `s >= 0` (u_geo units): each of
    `n_replicates` draws a FRESH random re-pairing of the REAL child
    multiset onto the REAL parent multiset (the exact same mechanism
    `delta_pair_stat`'s own null uses -- so each replicate's "who pairs
    with whom" varies exactly the way the real permutation null says it
    can, preserving the actual clustering), then adds a shift of size `s`
    IN THE DIRECTION OF THE OBSERVED EFFECT (`sign(observed_delta)`) to the
    resampled child values. `z` for the resulting rate is computed against
    `null_mean`/`null_std` -- the ALREADY-MEASURED real permutation null.

    `mde_delta_pair` is the mean rate-space effect (over the SAME
    resampled-plus-shift replicates used for the power check, at the
    converged `s`) minus `null_mean`, then `abs(...)`'d -- i.e. computed
    the same way `power_at` itself measures the effect, NOT by re-applying
    the shift to the real (already-effect-laden) pairing. That distinction
    matters whenever the real data's own effect already saturates the
    test (observed rate at a ceiling like 0 or 1): reusing the real
    pairing there would report the MDE as equal to the full observed
    effect, which only reflects "the real effect is already huge," not
    "this is the smallest effect this test could have detected." Always
    non-negative -- a magnitude, matching, and directly comparable to,
    `abs(observed_delta)`.
    """
    parent_r = np.asarray(parent_r, dtype=np.float64)
    child_r = np.asarray(child_r, dtype=np.float64)
    n = len(parent_r)
    rng = np.random.default_rng(seed)
    sign = 1.0 if observed_delta >= 0 else -1.0

    def rates_at(s: float) -> np.ndarray:
        shift = sign * s
        perms = np.argsort(rng.random((n_replicates, n)), axis=1)
        child_resampled = child_r[perms] + shift          # (n_replicates, n)
        return np.mean(child_resampled > parent_r[None, :], axis=1)

    def power_of(raw_rate: np.ndarray) -> float:
        z = (raw_rate - null_mean) / null_std if null_std > 0 else np.full(len(raw_rate), np.inf)
        return float(np.mean(np.abs(z) > z_thresh))

    span = max(float(np.std(child_r)) + float(np.std(parent_r)), 1e-6) * 6
    hi = span
    rates_hi = rates_at(hi)
    if power_of(rates_hi) < power_target:
        return {"mde_shift": float("nan"), "mde_delta_pair": float("nan"), "achievable": False,
                "power_at_max": power_of(rates_hi)}
    lo = 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        rates_mid = rates_at(mid)
        if power_of(rates_mid) >= power_target:
            hi, rates_hi = mid, rates_mid
        else:
            lo = mid
    mde_delta_pair = abs(float(rates_hi.mean()) - null_mean)
    return {"mde_shift": hi, "mde_delta_pair": mde_delta_pair, "achievable": True,
            "power_at_mde": power_of(rates_hi), "z_thresh": z_thresh, "power_target": power_target,
            "n_replicates": n_replicates, "n": n, "direction": sign}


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


def number4_report(npz, R: int = 10000, seed: int = 0, length_controls: bool = False,
                    mde_replicates: int = 0) -> dict:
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
        if mde_replicates:
            # Minimum detectable Delta_pair at this n, via plant-and-repermute.
            # Power analysis, so it is off by default (paper: Appendix F.1, not
            # the five-number report) -- pass --mde-replicates to switch it on.
            stat["mde"] = plant_mde(
                rho_sp_parent[parent_idx], rho_sp_child[child_idx],
                stat["null_mean"], stat["null_std"], stat["delta"],
                n_replicates=mde_replicates, seed=seed + 1)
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


def build_report(npz, R: int = 10000, seed: int = 0, length_controls: bool = False,
                 mde_replicates: int = 0) -> dict:
    return {"aperture_mode": str(npz["aperture_mode"]),
            "number4": number4_report(npz, R=R, seed=seed, length_controls=length_controls,
                                      mde_replicates=mde_replicates)}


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
        if "mde" in st:
            m = st["mde"]
            if m.get("achievable"):
                res = "RESOLVED" if abs(st["delta"]) >= m["mde_delta_pair"] else "BELOW MDE (underpowered)"
                lines.append(f"  {'':16s}    MDE(80% power) = {m['mde_delta_pair']*100:.2f} pp   "
                             f"|observed| = {abs(st['delta'])*100:.2f} pp   -> {res}")
            else:
                lines.append(f"  {'':16s}    MDE not achievable at this n "
                             f"(max power {m.get('power_at_max', float('nan')):.2f})")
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
