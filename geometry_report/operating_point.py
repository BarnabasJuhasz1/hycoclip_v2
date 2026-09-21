#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
NUMBER 1: where embeddings actually sit, in every radius convention at once,
read ONLY from a `scripts/extract_embeddings.py` .npz cache (no model, no
checkpoint, no train_config -- everything here is a function of `curv`,
`{entity}/d_geo`, and `{entity}/rho_sp`, all already in the .npz). float64
throughout, matching the .npz's own dtype.

Three conventions, side by side, per entity type:

    u_geo  = sqrt(c) * d_geo     -- tangent-space norm, pre-exp_map0
    u_sp   = sqrt(c) * rho_sp    -- Lorentz spatial norm, post-exp_map0 (the
                                     PRIMARY convention below -- matches the
                                     paper's Table 7 notation)
    u_poin = tanh(u_geo / 2)     -- the same point's Poincare-ball radius

See docs/CONVENTIONS.md for the `u_sp = sinh(u_geo)` identity relating the
first two; `u_poin` is the standard hyperboloid -> Poincare-ball radius map,
a function of `u_geo` alone.

Distortion markers (universal, NOT derived from any arm's config -- these
are properties of the sinh/asinh map itself, not of rho_min/theta_max/K):
`H(u) = u_sp / asinh(u_sp)` is how much a Euclidean reading of `u_sp`
understates the true geodesic distance `u_geo = asinh(u_sp)`; `u_sp = 0.84`
is the point where `H(u) ~= 1.10` (10% distortion), `u_sp = 1.00` is a
"non-local" marker (arbitrary but standard round-number cutoff). Both
markers are stated ONLY in the `u_sp` convention; the docstring-required
footnote below computes (never hardcodes) their `u_geo`-convention
equivalents via `asinh`, since mixing conventions in one column silently
compares different quantities.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

ENTITY_NAMES = ("full_image", "box_image", "full_text", "box_text")

# Universal distortion markers, in the u_sp (primary) convention only -- see
# module docstring. NOT arm-specific geometric constants (those belong in
# geometry_report/analytic.py, derived from config); these are fixed
# properties of the sinh/asinh distortion curve itself.
DISTORTION_10PCT_U_SP = 0.84
NONLOCAL_U_SP = 1.00


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
    }


def radius_conventions(npz, entity: str) -> dict:
    """All three conventions for one entity type, plus u_sp's distribution
    stats and the two distortion-marker fractions. `npz` is an already-open
    `np.load(...)` result (or equivalent mapping).

    c -> 0 (a Euclidean CLIP checkpoint, `aperture_mode == "euclidean"`):
    `u_geo = sqrt(c)*d_geo` and `u_sp = sqrt(c)*rho_sp` would both be
    trivially 0 for any finite d_geo/rho_sp -- not "still computing", just
    silently discarding the one number (raw feature norm) that exists in
    this limit. Since c -> 0 is exactly the regime where `d_geo == rho_sp`
    (`exp_map0`/`log_map0` are the identity there, see
    `scripts/extract_embeddings.py::entity_geometry`'s `euclidean` branch),
    `u_geo`/`u_sp` fall back to the RAW (unscaled) `d_geo`/`rho_sp` instead
    -- still meaningful, still comparable across samples, just not in the
    sqrt(c)-scaled convention (there is no curvature to scale by)."""
    c = float(npz["curv"])
    d_geo = np.asarray(npz[f"{entity}/d_geo"], dtype=np.float64)
    rho_sp = np.asarray(npz[f"{entity}/rho_sp"], dtype=np.float64)

    if c > 0:
        sqrt_c = math.sqrt(c)
        u_geo = sqrt_c * d_geo
        u_sp = sqrt_c * rho_sp
    else:
        u_geo = d_geo
        u_sp = rho_sp
    u_poin = np.tanh(u_geo / 2.0)
    H = u_sp / np.arcsinh(u_sp)

    return {
        "entity": entity,
        "n": len(u_sp),
        "euclidean": c <= 0,
        "u_geo": u_geo,
        "u_sp": u_sp,
        "u_poin": u_poin,
        "H": H,
        "u_sp_stats": _stats(u_sp),
        "H_stats": _stats(H),
        "pct_above_distortion_marker": 100.0 * float(np.mean(u_sp > DISTORTION_10PCT_U_SP)),
        "pct_above_nonlocal_marker": 100.0 * float(np.mean(u_sp >= NONLOCAL_U_SP)),
    }


def distortion_marker_geodesic_equivalents() -> dict:
    """The u_geo-convention equivalents of the two u_sp markers above,
    computed (not hardcoded) via u_geo = asinh(u_sp). Footnote-only --
    never used to threshold u_geo data (see module docstring: never mix
    the two conventions in one column)."""
    return {
        "distortion_10pct_u_geo": math.asinh(DISTORTION_10PCT_U_SP),
        "nonlocal_u_geo": math.asinh(NONLOCAL_U_SP),
    }


def build_report(npz) -> dict:
    entity_types = [e for e in ENTITY_NAMES if f"{e}/d_geo" in npz.files]
    per_entity = {e: radius_conventions(npz, e) for e in entity_types}
    return {"entity_types": entity_types, "per_entity": per_entity, "footnote": distortion_marker_geodesic_equivalents()}


def format_report(report: dict) -> str:
    lines = ["# NUMBER 1 -- radius operating point (per entity type)", ""]
    for e in report["entity_types"]:
        r = report["per_entity"][e]
        s = r["u_sp_stats"]
        lines.append(f"## {e}  (N={r['n']})" + ("  [euclidean: c=0, u_sp is the RAW feature norm, not sqrt(c)*rho_sp]" if r["euclidean"] else ""))
        lines.append(
            f"  u_sp:  median={s['median']:.4f}  p95={s['p95']:.4f}  p99={s['p99']:.4f}  "
            f"max={s['max']:.4f}  mean={s['mean']:.4f} +- sd={s['sd']:.4f}"
        )
        hs = r["H_stats"]
        lines.append(f"  H(u) = u_sp/asinh(u_sp):  median={hs['median']:.4f}  p95={hs['p95']:.4f}  max={hs['max']:.4f}")
        if r["euclidean"]:
            lines.append(
                "  (distortion markers below were calibrated for the sqrt(c)-scaled hyperbolic convention; "
                "at c=0 there is no curvature to distort, so these percentages describe the raw-norm "
                "distribution only, not a meaningful hyperbolic-distortion reading)"
            )
        lines.append(
            f"  % above {DISTORTION_10PCT_U_SP} (10% distortion marker, u_sp convention): "
            f"{r['pct_above_distortion_marker']:.2f}%"
        )
        lines.append(
            f"  % above {NONLOCAL_U_SP} (non-local regime marker, u_sp convention): "
            f"{r['pct_above_nonlocal_marker']:.2f}%"
        )
        lines.append("")
    fn = report["footnote"]
    lines.append(
        f"Footnote (auto-generated, u_geo convention -- never used to threshold u_geo data above): "
        f"the {DISTORTION_10PCT_U_SP} distortion marker is {fn['distortion_10pct_u_geo']:.4f} in the "
        f"geodesic (u_geo) convention (since sinh({fn['distortion_10pct_u_geo']:.4f}) = {DISTORTION_10PCT_U_SP}); "
        f"the {NONLOCAL_U_SP} non-local marker is {fn['nonlocal_u_geo']:.4f} there."
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="A scripts/extract_embeddings.py output .npz.")
    _A = parser.parse_args()
    npz = np.load(_A.npz, allow_pickle=True)
    print(format_report(build_report(npz)))


if __name__ == "__main__":
    main()
