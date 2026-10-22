#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Number 5 -- the INCREMENTAL R^2 of radius beyond cosine, on a
taxonomy-distance regression over concept pairs. Aperture-free (still
computes at c -> 0 for a Euclidean CLIP checkpoint).

For every sampled pair (i, j):
    d_tree(i, j)  = tree distance (via ground-truth parent pointers,
                    depth[i] + depth[j] - 2*depth[LCA(i,j)])
    d_cos(i, j)   = 1 - cosine_similarity(spatial_i, spatial_j)   (plain
                    Euclidean cosine DISTANCE -- well-defined at any
                    curvature, including c=0; NOT `hycoclip.lorentz.oxy_angle`)
    rho_diff(i,j) = |rho_sp_i - rho_sp_j|

Two OLS fits of d_tree over the SAME pairs:
    (i)  d_tree ~ b0 + b1*d_cos
    (ii) d_tree ~ b0 + b1*d_cos + b2*rho_diff

    R^2_cos       = R^2 of (i)
    R^2_norm_only = R^2 of d_tree ~ b0 + b2*rho_diff ALONE (no cosine term --
                    the raw, unpartialed explanatory power of radius, for
                    context; not what Delta_R2_norm is)
    Delta_R2_norm = R^2 of (ii) - R^2 of (i)  -- the radius term's INCREMENT
                    once cosine's contribution is already accounted for.
                    This is the point of the statistic: a model whose radial
                    signal is fully redundant with cosine scores ~0 here
                    even if radius alone (R^2_norm_only) or radius-vs-depth
                    directly (see supplementary.py's radial_depth_regression)
                    look informative. Partialing out angular structure is
                    exactly what those two simpler diagnostics cannot do.

Mantel significance test for Delta_R2_norm: since pairwise distances over
n objects are NOT independent observations (each object appears in n-1
pairs), the null must permute the LABELS of one distance quantity -- i.e.
pick a random relabelling `perm` of the n underlying nodes and use
`d_tree_null(i,j) = D_tree[perm[i], perm[j]]` for the SAME (i,j) pairs and
the SAME (unpermuted) d_cos/rho_diff -- NOT an independent shuffle of the
individual pairwise entries, which would destroy the metric structure
(a valid distance matrix relabelled is still a valid distance matrix; an
arbitrary shuffle of its entries generally is not, and materially
understates the true null variance). R=10000 relabellings, giving a null
distribution of Delta_R2_norm; `mantel_p = (count(null >= observed) + 1) /
(R + 1)` (one-sided, add-one/Empirical-Bayes correction), floored at
`1/(R+1)` and displayed as "< 1e-4" (for R=10000) rather than a false-precision
0 when the observed value beats every permutation.

`taxonomy_pearson_r` = Pearson correlation(d_cos, d_tree) -- POSITIVE for
genuine structure under this distance-distance convention (both grow
together: farther in the tree -> more cosine-dissimilar), the opposite sign
from supplementary.py's cosine_taxonomy_correlation (similarity, not
distance, vs tree distance -- expected negative there). `R^2_cos ==
taxonomy_pearson_r**2` exactly (R^2 of a univariate OLS fit is the squared
Pearson correlation) -- asserted, not just documented, as a no-drift check.

Requires ground-truth tree structure (`synthetic_tree_parent`/
`synthetic_tree_depth` in the .npz) -- "n/a" without it (real, non-synthetic
probe sets have no depth ground truth today).

Performance note: set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1` in the environment before running this on a shared/HPC
node -- BLAS's default thread-spawning turns the many small per-permutation
matrix ops here (R of them, each on a tiny (n_pairs, <=3) design matrix)
catastrophically slow (observed ~1s of actual CPU work next to ~10 minutes
of thread-spawn/teardown syscall overhead on this repo's cluster). Must be
set BEFORE numpy is imported (i.e. before the process starts, not from
inside this module) to take effect.
"""
from __future__ import annotations

import argparse
import itertools
import math

import numpy as np




# Inlined from the former geometry_report/supplementary.py (removed: the paper's
# five-number report has no item for it).
def _lca_depth(parent: np.ndarray, depth: np.ndarray, i: int, j: int) -> int:
    while depth[i] > depth[j]:
        i = int(parent[i])
    while depth[j] > depth[i]:
        j = int(parent[j])
    while i != j:
        i, j = int(parent[i]), int(parent[j])
    return int(depth[i])


def subsample_pairs(n: int, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    all_pairs = list(itertools.combinations(range(n), 2))
    if len(all_pairs) > max_pairs:
        chosen = rng.choice(len(all_pairs), size=max_pairs, replace=False)
        return [all_pairs[k] for k in chosen]
    return all_pairs

ENTITY_NAMES = ("full_image", "box_image", "full_text", "box_text")
Z_THRESH = 1.6


def _all_pairs_tree_distance_matrix(parent: np.ndarray, depth: np.ndarray) -> np.ndarray:
    n = len(depth)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = depth[i] + depth[j] - 2 * _lca_depth(parent, depth, i, j)
            D[i, j] = D[j, i] = d
    return D


def _r2_ols_batch_varying_X(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R^2 of the OLS fit(s) `y ~ X` for a design matrix X that VARIES per
    replicate (unlike `_r2_ols_batch`, which reuses one fixed X's pseudo-
    inverse) -- needed by `plant_mde_number5`, where the planted `d_norm`
    column differs every replicate. X: (R, n, p), Y: (R, n). Via the normal
    equations, batched over R with einsum + `np.linalg.solve` (numpy
    broadcasts over leading dims for both)."""
    XtX = np.einsum("rnp,rnq->rpq", X, X)      # (R, p, p)
    XtY = np.einsum("rnp,rn->rp", X, Y)         # (R, p)
    coef = np.linalg.solve(XtX, XtY)             # (R, p)
    y_pred = np.einsum("rnp,rp->rn", X, coef)    # (R, n)
    resid = Y - y_pred
    ss_res = np.sum(resid ** 2, axis=-1)
    y_mean = Y.mean(axis=-1, keepdims=True)
    ss_tot = np.sum((Y - y_mean) ** 2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_tot > 0, 1 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0), 0.0)


def _r2_ols_batch(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R^2 of the OLS fit(s) `y ~ X` (X includes an intercept column), one
    per row of Y, for a FIXED design matrix X. X: (n, p). Y: (n,) or (R, n).
    Returns a scalar (Y 1-D) or shape (R,) (Y 2-D) -- vectorized so a batch
    of R permuted response vectors reuses the same X^+ pseudo-inverse."""
    pinv_X = np.linalg.pinv(X)          # (p, n)
    coef = Y @ pinv_X.T                  # (..., p)
    y_pred = coef @ X.T                  # (..., n)
    resid = Y - y_pred
    ss_res = np.sum(resid ** 2, axis=-1)
    y_mean = Y.mean(axis=-1, keepdims=True)
    ss_tot = np.sum((Y - y_mean) ** 2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0), 0.0)
    return r2


def mantel_p_value(count_ge: int, R: int) -> tuple[float, str]:
    """One-sided Mantel p-value with the add-one (Empirical-Bayes) floor
    correction: `(count_ge + 1) / (R + 1)`, where `count_ge` is how many of
    the R null draws were >= the observed statistic. Floored at `1/(R+1)`
    (never literally 0 -- R permutations cannot certify a smaller p than
    that) and displayed as "< 1e-4" (matching R=10000's floor, 1/10001)
    rather than the false precision of printing that tiny float directly,
    whenever the observed value beat every single null draw."""
    p = (count_ge + 1) / (R + 1)
    display = "< 1e-4" if count_ge == 0 else f"{p:.4f}"
    return p, display


def _core_number5(spatial: np.ndarray, u_geo: np.ndarray, D_tree: np.ndarray, i_idx: np.ndarray, j_idx: np.ndarray,
                   R: int, seed: int, position: np.ndarray | None = None, mde_replicates: int = 0,
                   mde_seed: int = 1) -> dict:
    """Shared regression + Mantel core: takes an ALREADY-BUILT `D_tree`
    (n_nodes, n_nodes) distance matrix and pair indices (into `spatial`/
    `u_geo`, which are per-NODE arrays of length n_nodes) -- used by both
    the synthetic ground-truth path (`number5_report`) and the WordNet path
    (`number5_wordnet_report`). `u_geo` is `sqrt(c)*d_geo` (or raw `d_geo`
    at c<=0 -- see `number5_report`'s c=0 handling) so `d_norm` is in the
    same convention geometry_report/directed.py's Number 4 uses (matches
    the "u_geo, not u_sp" instruction and its c=0 fix)."""
    n = spatial.shape[0]
    n_pairs = len(i_idx)

    vi, vj = spatial[i_idx], spatial[j_idx]
    cos_sim = np.sum(vi * vj, axis=1) / (np.linalg.norm(vi, axis=1) * np.linalg.norm(vj, axis=1) + 1e-12)
    d_cos = 1.0 - cos_sim
    d_norm = np.abs(u_geo[i_idx] - u_geo[j_idx])
    d_tree = D_tree[i_idx, j_idx]

    ones = np.ones(n_pairs)
    X_cos = np.stack([ones, d_cos], axis=1)
    X_full = np.stack([ones, d_cos, d_norm], axis=1)
    X_norm = np.stack([ones, d_norm], axis=1)

    r2_cos = float(_r2_ols_batch(X_cos, d_tree))
    r2_full = float(_r2_ols_batch(X_full, d_tree))
    r2_norm_only = float(_r2_ols_batch(X_norm, d_tree))
    delta_r2_norm = r2_full - r2_cos

    taxonomy_r = float(np.corrcoef(d_cos, d_tree)[0, 1]) if np.std(d_cos) > 0 and np.std(d_tree) > 0 else 0.0
    assert abs(taxonomy_r ** 2 - r2_cos) < 1e-8, (
        f"R^2_cos ({r2_cos}) != taxonomy_pearson_r^2 ({taxonomy_r**2}) -- this is an algebraic "
        f"identity for a univariate OLS fit; disagreement is a bug in this module, not a finding."
    )

    # Mantel: permute the LABELS of d_tree (a random relabelling of the n
    # underlying nodes, applied consistently to BOTH indices of every pair),
    # not its individual pairwise entries -- see module docstring.
    rng = np.random.default_rng(seed)
    label_perms = np.argsort(rng.random((R, n)), axis=1)          # (R, n): label_perms[r, k] = new label of node k
    d_tree_null = D_tree[label_perms[:, i_idx], label_perms[:, j_idx]]  # (R, n_pairs)

    r2_cos_null = _r2_ols_batch(X_cos, d_tree_null)
    r2_full_null = _r2_ols_batch(X_full, d_tree_null)
    delta_null = r2_full_null - r2_cos_null

    count_ge = int(np.sum(delta_null >= delta_r2_norm))
    mantel_p, mantel_p_display = mantel_p_value(count_ge, R)
    mantel_null_mean, mantel_null_std = float(delta_null.mean()), float(delta_null.std(ddof=1))

    result = {
        "n": n, "n_pairs": n_pairs, "R": R,
        "r2_cos": r2_cos,
        "r2_norm_only": r2_norm_only,
        "r2_full": r2_full,
        "delta_r2_norm": delta_r2_norm,
        "mantel_p": mantel_p,
        "mantel_p_display": mantel_p_display,
        "mantel_null_mean": mantel_null_mean,
        "mantel_null_std": mantel_null_std,
        "taxonomy_pearson_r": taxonomy_r,
    }

    if mde_replicates > 0:
        if position is None:
            raise ValueError("mde_replicates > 0 requires `position` (a per-node ground-truth-tied scalar -- "
                              "see plant_mde_number5's docstring for why it can't be derived from u_geo itself).")
        result["mde"] = plant_mde_number5(u_geo, position, D_tree, i_idx, j_idx, X_cos, d_cos,
                                           mantel_null_mean, mantel_null_std, delta_r2_norm,
                                           n_replicates=mde_replicates, seed=mde_seed)
    return result


def plant_mde_number5(u_geo: np.ndarray, position: np.ndarray, D_tree: np.ndarray,
                       i_idx: np.ndarray, j_idx: np.ndarray, X_cos: np.ndarray, d_cos: np.ndarray,
                       null_mean: float, null_std: float, observed_delta_r2: float,
                       z_thresh: float = Z_THRESH, power_target: float = 0.8,
                       n_replicates: int = 1000, seed: int = 0) -> dict:
    """MDE for Delta_R2_norm, by the SAME plant-and-repermute logic as
    geometry_report/directed.py's Number 4 `plant_mde`: NOT independent
    Bernoulli draws (pairwise distances over a fixed node set are not
    independent observations -- the same clustering concern Number 4's
    docstring raises).

    `position` is a per-node scalar tied to GROUND-TRUTH tree structure --
    the synthetic tree's real `depth`, or (for the WordNet path) the
    coarse/fine indicator, cifar100_hier's one known real depth-like split.
    It must NOT be derived from `u_geo` itself (an earlier version of this
    function used each node's own `u_geo` RANK, which is uncorrelated with
    the actual tree by construction -- planting a shift along it could
    never move power above ~0 regardless of magnitude; caught because
    `plant_mde_number5` returned `achievable=False` even at the search's
    widest span on real data, an impossible result given a clearly nonzero
    Mantel-significant Delta_R2_norm was already observed at shift=0).

    Second bug caught the same way, more subtle: the planted shift for
    replicate `r` must be indexed by THAT replicate's own relabelling
    `label_perms[r]`, not by each node's fixed real position. If it isn't,
    the planted radial signal (tied to real node identity) and the outcome
    each replicate is tested against (`d_tree` relabelled to a DIFFERENT,
    randomized node correspondence) are decorrelated by construction --
    `power_of` then sits flat near the null's own false-positive rate
    (~0.10-0.13 here) NO MATTER HOW LARGE `s` gets, since for large `s`,
    `d_norm_planted` converges to a pure rescaling of `|position[i]-position[j]|`
    (R^2 is scale-invariant to a regressor's affine rescaling, so it plateaus
    at whatever ceiling THAT shape alone can explain -- and against a
    relabelled, hence position-scrambled, `d_tree`, that ceiling is ~0).
    Fixed by relabelling `position` the SAME way as `d_tree` per replicate:
    `d_norm_planted_r(i,j) = |(u_geo[i] + sign*s*position_centered[perm_r[i]])
    - (u_geo[j] + sign*s*position_centered[perm_r[j]])|`, `d_tree_r(i,j) =
    D_tree[perm_r[i], perm_r[j]]` -- BOTH driven by the same `perm_r`, so
    the planted signal and the tested outcome stay consistent within each
    replicate (verified: power now rises monotonically with `s` and
    saturates at 1.0, not ~0.1, for a shift comparable to the real effect's
    own scale).

    `mde_delta_r2` is the MEAN Delta_R2_norm over the converged shift's own
    replicates (not the real, unpermuted pairing -- see directed.py's
    `plant_mde` docstring for why that distinction matters whenever the
    real effect is already large).
    """
    n = len(u_geo)
    n_pairs = len(i_idx)
    rng = np.random.default_rng(seed)
    position_centered = np.asarray(position, dtype=np.float64)
    position_centered = position_centered - position_centered.mean()
    sign = 1.0 if observed_delta_r2 >= 0 else -1.0

    def delta_r2_at(s: float) -> np.ndarray:
        label_perms = np.argsort(rng.random((n_replicates, n)), axis=1)   # (R, n)
        d_tree_resampled = D_tree[label_perms[:, i_idx], label_perms[:, j_idx]]        # (R, n_pairs)
        pos_relabelled = position_centered[label_perms]                                 # (R, n)
        u_i = u_geo[i_idx][None, :] + sign * s * pos_relabelled[:, i_idx]              # (R, n_pairs)
        u_j = u_geo[j_idx][None, :] + sign * s * pos_relabelled[:, j_idx]
        d_norm_planted = np.abs(u_i - u_j)                                              # (R, n_pairs)
        X_full_planted = np.stack([np.ones((n_replicates, n_pairs)), np.tile(d_cos, (n_replicates, 1)),
                                    d_norm_planted], axis=-1)                            # (R, n_pairs, 3)
        r2_cos_r = _r2_ols_batch(X_cos, d_tree_resampled)
        r2_full_r = _r2_ols_batch_varying_X(X_full_planted, d_tree_resampled)
        return r2_full_r - r2_cos_r

    def power_of(delta: np.ndarray) -> float:
        z = (delta - null_mean) / null_std if null_std > 0 else np.full(len(delta), np.inf)
        return float(np.mean(np.abs(z) > z_thresh))

    span = max(float(np.std(u_geo)), 1e-6) * 6
    hi = span
    delta_hi = delta_r2_at(hi)
    if power_of(delta_hi) < power_target:
        return {"mde_shift": float("nan"), "mde_delta_r2": float("nan"), "achievable": False,
                "power_at_max": power_of(delta_hi)}
    lo = 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        delta_mid = delta_r2_at(mid)
        if power_of(delta_mid) >= power_target:
            hi, delta_hi = mid, delta_mid
        else:
            lo = mid
    mde_delta_r2 = abs(float(delta_hi.mean()) - null_mean)
    return {"mde_shift": hi, "mde_delta_r2": mde_delta_r2, "achievable": True,
            "power_at_mde": power_of(delta_hi), "z_thresh": z_thresh, "power_target": power_target,
            "n_replicates": n_replicates, "n": n}


def number5_stat(spatial: np.ndarray, d_geo: np.ndarray, curv: float, parent: np.ndarray, depth: np.ndarray,
                  max_pairs: int = 20000, R: int = 10000, seed: int = 0, mde_replicates: int = 0) -> dict:
    spatial = np.asarray(spatial, dtype=np.float64)
    d_geo = np.asarray(d_geo, dtype=np.float64)
    parent = np.asarray(parent, dtype=np.int64)
    depth = np.asarray(depth, dtype=np.int64)
    n = spatial.shape[0]
    sqrt_c = math.sqrt(curv) if curv > 0 else 1.0   # c<=0 (Euclidean): u_geo falls back to raw d_geo, see directed.py
    u_geo = sqrt_c * d_geo

    pairs = subsample_pairs(n, max_pairs, seed)
    i_idx = np.array([p[0] for p in pairs], dtype=np.int64)
    j_idx = np.array([p[1] for p in pairs], dtype=np.int64)

    D_tree = _all_pairs_tree_distance_matrix(parent, depth)
    return _core_number5(spatial, u_geo, D_tree, i_idx, j_idx, R, seed, position=depth.astype(np.float64),
                          mde_replicates=mde_replicates)


def number5_report(npz, entity: str | None = None, max_pairs: int = 20000, R: int = 10000, seed: int = 0,
                    mde_replicates: int = 0, mde_seed: int = 1) -> dict | None:
    if entity is None:
        entity = next((e for e in ENTITY_NAMES if f"{e}/rho_sp" in npz.files), None)
    if entity is None or "synthetic_tree_depth" not in npz.files or "synthetic_tree_parent" not in npz.files:
        return None
    spatial = npz[f"{entity}/spatial"]
    d_geo = npz[f"{entity}/d_geo"]
    curv = float(npz["curv"])
    parent = npz["synthetic_tree_parent"]
    depth = npz["synthetic_tree_depth"]
    return number5_stat(spatial, d_geo, curv, parent, depth, max_pairs=max_pairs, R=R, seed=seed,
                         mde_replicates=mde_replicates)


def _fine_coarse_group_index(sample_keys: list[str]) -> np.ndarray:
    """For each of the 100 "fine:<label>" sample_keys, its coarse
    superclass's index (0..19) in `hycoclip.probe_sets.CIFAR100_HIERARCHY`
    -- real ground-truth tree structure (which of the 20 coarse groups a
    leaf sits under), used as `leaf_only=True`'s `position` for
    `plant_mde_number5` (the all-pairs call's coarse/fine 0/1 indicator is
    constant, hence useless, once the analysis is restricted to the 100
    leaves alone -- see `number5_wordnet_report`'s docstring)."""
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from hycoclip.probe_sets import CIFAR100_HIERARCHY
    coarse_of = {}
    for group_idx, (_coarse, fines) in enumerate(CIFAR100_HIERARCHY.items()):
        for fine_label in fines:
            coarse_of[fine_label] = group_idx
    out = np.array([coarse_of[k.split(":", 1)[1]] for k in sample_keys], dtype=np.float64)
    return out


def number5_wordnet_report(npz, D_tree: np.ndarray, entity: str = "full_text", R: int = 10000, seed: int = 0,
                            mde_replicates: int = 1000, mde_seed: int = 1, leaf_only: bool = False,
                            radius: str = "rho_sp") -> dict:
    """Number 5 on REAL data: `D_tree` (n_nodes, n_nodes) is a precomputed
    WordNet path-distance matrix (see geometry_report/cifar100_wordnet.py),
    in the SAME node order as `npz["sample_key"]` (cifar100_hier's 120
    class-prompt texts, 20 coarse + 100 fine -- extract_embeddings.py always
    sorts by sample_key, so this order is identical across every checkpoint's
    extraction of this probe set; verified, not merely assumed).

    `leaf_only=False` (default): all C(120,2)=7140 pairs (no subsampling),
    spanning coarse-coarse / coarse-fine / fine-fine together. Coarse-fine
    pairs carry a real, LARGE depth difference (a coarse node is an
    ancestor of its fine children, never a sibling), so this is more
    sensitive than a same-level comparison -- an EXTENSION beyond the
    paper's own Table 5 setup, not a same-level comparison to it.

    `leaf_only=True`: restricted to the 100 fine leaves only, all
    C(100,2)=4950 same-level pairs, where radial depth differences are
    structurally small (no leaf is an ancestor of another) -- this is the
    comparable-to-the-paper's-Table-5 setup, and the one the module's
    printed caveat ("bounds the radial share of the LEAF-LEVEL taxonomy
    signal") actually describes. `position` here is each leaf's coarse
    SUPERCLASS index (0..19, `_fine_coarse_group_index`) rather than the
    all-pairs call's coarse/fine indicator, which is constant (hence
    useless for planting) once no coarse nodes remain in the pool.

    `radius`: "rho_sp" (default) is the paper's Eq. 5 exactly, |rho_i - rho_j|
    with rho the Lorentz spatial norm (scaled by sqrt(c), which R^2 ignores).
    "d_geo" is the earlier tangent-norm variant (u_geo = asinh(u_sp)), kept
    for comparison with results produced before the paper alignment.
    """
    spatial = np.asarray(npz[f"{entity}/spatial"], dtype=np.float64)
    if radius not in ("rho_sp", "d_geo"):
        raise ValueError(f"radius must be 'rho_sp' or 'd_geo', got {radius!r}")
    r = np.asarray(npz[f"{entity}/{radius}"], dtype=np.float64)
    curv = float(npz["curv"])
    sqrt_c = math.sqrt(curv) if curv > 0 else 1.0
    u_geo = sqrt_c * r   # named u_geo for _core_number5's signature; u_sp when radius="rho_sp"

    sample_keys = [str(k) for k in npz["sample_key"]]

    if leaf_only:
        node_idx = np.array([i for i, k in enumerate(sample_keys) if k.startswith("fine:")], dtype=np.int64)
        spatial = spatial[node_idx]
        u_geo = u_geo[node_idx]
        D_tree = D_tree[np.ix_(node_idx, node_idx)]
        leaf_keys = [sample_keys[i] for i in node_idx]
        position = _fine_coarse_group_index(leaf_keys)
    else:
        # coarse/fine indicator (0/1) -- cifar100_hier's one known real
        # depth-like split, used ONLY as plant_mde_number5's `position`
        # (the ground-truth-tied scalar to plant a shift along).
        position = np.array([0.0 if k.startswith("coarse:") else 1.0 for k in sample_keys], dtype=np.float64)

    n = spatial.shape[0]
    pairs = list(itertools.combinations(range(n), 2))
    i_idx = np.array([p[0] for p in pairs], dtype=np.int64)
    j_idx = np.array([p[1] for p in pairs], dtype=np.int64)

    return _core_number5(spatial, u_geo, D_tree, i_idx, j_idx, R, seed, position=position,
                          mde_replicates=mde_replicates, mde_seed=mde_seed)


def build_report(npz, R: int = 10000, seed: int = 0, max_pairs: int = 20000) -> dict:
    return {"number5": number5_report(npz, R=R, seed=seed, max_pairs=max_pairs)}


def format_report(report: dict) -> str:
    lines = ["# Number 5 -- incremental R^2 of radius beyond cosine (aperture-free -- valid at c -> 0)", ""]
    s = report["number5"]
    if s is None:
        lines.append("n/a: no ground-truth tree structure in this .npz (synthetic_* probe sets only)")
        return "\n".join(lines)
    lines.append(
        f"R^2_cos={s['r2_cos']:.4f}  R^2_norm-only={s['r2_norm_only']:.4f}  "
        f"Delta_R^2_norm={s['delta_r2_norm']:+.4f}  Mantel_p={s['mantel_p_display']}  "
        f"taxonomy_r={s['taxonomy_pearson_r']:+.4f}  (N={s['n']}, N_pairs={s['n_pairs']}, R={s['R']})"
    )
    lines.append(
        f"  [Mantel null: {s['mantel_null_mean']:+.4f} +- {s['mantel_null_std']:.4f}; "
        f"R^2_full={s['r2_full']:.4f}]"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="A scripts/extract_embeddings.py output .npz.")
    parser.add_argument("--R", type=int, default=10000, help="Mantel permutation repetitions.")
    parser.add_argument("--max-pairs", type=int, default=20000, help="Pair subsample cap.")
    parser.add_argument("--seed", type=int, default=0)
    _A = parser.parse_args()
    npz = np.load(_A.npz, allow_pickle=True)
    report = build_report(npz, R=_A.R, seed=_A.seed, max_pairs=_A.max_pairs)
    print(format_report(report))


if __name__ == "__main__":
    main()
