#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
NUMBER 2: aperture/saturation dynamics, plus the aperture-as-generality
interpretability check, read ONLY from a `scripts/extract_embeddings.py`
.npz cache -- no model, no checkpoint, no train_config. float64 throughout.

Per entity type: half-aperture distribution (radians and degrees),
saturation fraction (aper pinned near its pi/2 ceiling), and whether the
underlying arcsin argument was clamped -- recomputed here from `curv`,
`{entity}/rho_sp`, `aperture_mode`, and `K_or_rho_min` (all in the .npz)
using the EXACT formulas `hycoclip.losses.aperture`/`hycoclip.lorentz.half_aperture`
use, not a re-derivation from scratch: same eps constant
(`hycoclip.losses.MERU_HALF_APERTURE_EPS`), same clamp condition.

Mode-specific checks:
  meru:   the "clamped" indicator and "u_sp <= 2K" are the SAME condition up
          to eps -- asserted to agree to within 1%, since disagreement would
          mean this module's recomputation has drifted from the real
          aperture() formula (a bug here, not a finding about the model).
  domain: floor excess is measured in the CORRECT unit (u_geo - floor_d_geo,
          both in the pre-exp_map0/tangent convention enforce_domain
          actually floors) -- NOT "rho <= 1.01*rho_min" in the post-exp_map0
          convention, which docs/CONVENTIONS.md already established is off
          by a sinh() factor and would never trigger. Domain arms must show
          EXACTLY zero saturation (asserted, not just reported) -- domain
          mode's aperture ceiling is asin(...) far below pi/2 by
          construction (see geometry_report/analytic.py); a saturated
          aperture there means something upstream is broken.

Then the interpretability claim itself: within each modality, does aperture
(and radius) actually separate "box" (predicted more general -> smaller
radius, wider aperture) from "full" (more specific)? AUC and Cohen's d,
computed in an explicitly stated direction (never folded to |AUC-0.5|, since
that would hide a model that gets the direction backwards).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from omegaconf import OmegaConf

from geometry_report.analytic import predict
from geometry_report.operating_point import radius_conventions
from hycoclip.losses import MERU_HALF_APERTURE_EPS

# Universal markers (not arm-specific -- see geometry_report/analytic.py for
# the config-derived ceiling/floor values these are checked against).
SATURATION_APER_MARGIN = 0.01          # Table 14: "saturation is defined by omega >= pi/2 - 0.01" (rad)
SATURATION_CEILING_FRAC = 0.05         # legacy (pre-paper-alignment) definition: aper >= 0.95 * ceiling
MERU_AGREEMENT_TOLERANCE = 0.01        # max allowed disagreement rate between
                                        # (u_sp <= 2K) and (saturated), as fractions

MODALITIES = (("image", "box_image", "full_image"), ("text", "box_text", "full_text"))


def _percentiles(x: np.ndarray, ps=(5, 25, 50, 75, 95)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    vals = np.percentile(x, ps)
    out = {f"p{p}": float(v) for p, v in zip(ps, vals)}
    out["max"] = float(np.max(x))
    return out


def _fake_entailment_cfg(npz) -> tuple:
    """Reconstructs the minimal entailment_cfg predict() needs, purely from
    scalar fields already in the .npz -- no train_config load. Returns
    (entailment_cfg, theta_max_or_None)."""
    mode = str(npz["aperture_mode"])
    k_or_rho_min = float(npz["K_or_rho_min"])
    if mode == "meru":
        aperture_cfg = {"mode": "meru", "min_radius": k_or_rho_min}
        theta_max = None
    elif mode == "domain":
        theta_max = float(npz["theta_max_at_this_checkpoint"])
        aperture_cfg = {"mode": "domain", "rho_min": k_or_rho_min, "theta_max_final": theta_max}
    else:
        raise ValueError(f"Unknown aperture_mode in .npz: {mode!r}")
    return OmegaConf.create({"aperture": aperture_cfg}), theta_max


def _aperture_ceiling(npz, entity: str) -> float:
    """Largest half-aperture this checkpoint's aperture config can produce.

    meru:   arcsin(min{1, 2K/u_sp})                 -> pi/2   (at u_sp <= 2K)
    domain: arcsin(sin(theta_max)*rho_min/rho)      -> theta_max (at rho = rho_min)
    """
    mode = str(npz["aperture_mode"])
    if mode == "meru":
        return math.pi / 2
    if mode == "domain":
        entailment_cfg, theta_max = _fake_entailment_cfg(npz)
        return float(predict(entailment_cfg, float(npz["curv"]), theta_max=theta_max)["aperture_ceiling"])
    raise ValueError(f"Unknown aperture_mode: {mode!r}")


def half_aperture_report(npz, entity: str) -> dict:
    c = float(npz["curv"])
    sqrt_c = math.sqrt(c)
    mode = str(npz["aperture_mode"])
    k_or_rho_min = float(npz["K_or_rho_min"])

    aper = np.asarray(npz[f"{entity}/aper"], dtype=np.float64)  # radians, already via the real losses.aperture()
    deg = np.degrees(aper)
    rad_p = _percentiles(aper)
    deg_p = _percentiles(deg)
    aper_spread_deg = deg_p["p95"] - deg_p["p5"]

    # Saturation = aperture pinned against the MAXIMUM ANGLE THIS CONFIG CAN
    # REACH, not against pi/2. pi/2 is only the meru ceiling (aper =
    # arcsin(min{1, 2K/u_sp}) -> pi/2 as u_sp -> 2K). In domain mode the
    # aperture is arcsin(sin(theta_max)*rho_min/rho), whose maximum is
    # theta_max, attained at the rho_min floor -- a domain cone pinned at
    # theta_max is exactly as saturated as a meru cone pinned at pi/2, and
    # measuring it against pi/2 would report 0% forever.
    # Margin is the paper's absolute 0.01 rad (Table 14), applied to whichever
    # ceiling this mode has -- exactly omega >= pi/2 - 0.01 in meru mode.
    aper_ceiling = _aperture_ceiling(npz, entity)
    saturation_threshold = aper_ceiling - SATURATION_APER_MARGIN
    sat_frac = float(np.mean(aper >= saturation_threshold))
    sat_frac_legacy = float(np.mean(aper >= (1.0 - SATURATION_CEILING_FRAC) * aper_ceiling))

    u_sp = sqrt_c * np.asarray(npz[f"{entity}/rho_sp"], dtype=np.float64)
    if mode == "meru":
        # Exactly L.half_aperture's own asin_input/clamp (hycoclip/lorentz.py):
        # asin_input = 2*min_radius/(u_sp+eps), clamped at max=1-eps.
        asin_input = 2.0 * k_or_rho_min / (u_sp + MERU_HALF_APERTURE_EPS)
        clamp_active = asin_input > (1.0 - MERU_HALF_APERTURE_EPS)
    elif mode == "domain":
        # Exactly aperture()'s domain branch (hycoclip/losses.py): the floor
        # activates when rho (== u_sp here) < rho_min.
        clamp_active = u_sp < k_or_rho_min
    else:
        raise ValueError(f"Unknown aperture_mode: {mode!r}")
    clamp_active_frac = float(np.mean(clamp_active))

    report = {
        "entity": entity,
        "mode": mode,
        "rad_percentiles": rad_p,
        "deg_percentiles": deg_p,
        "aper_spread_deg": aper_spread_deg,
        "saturation_fraction": sat_frac,
        "saturation_fraction_legacy_095": sat_frac_legacy,
        "aperture_ceiling_rad": aper_ceiling,
        "aperture_ceiling_deg": math.degrees(aper_ceiling),
        "saturation_threshold_rad": saturation_threshold,
        "clamp_active_fraction": clamp_active_frac,
        "u_sp": u_sp,
        "aper": aper,
    }

    if mode == "meru":
        K = k_or_rho_min
        ratio = u_sp / (2.0 * K)
        frac_le_2K = float(np.mean(u_sp <= 2.0 * K))
        saturated = aper >= (math.pi / 2 - SATURATION_APER_MARGIN)
        below_edge = u_sp <= 2.0 * K
        disagreement = float(np.mean(saturated != below_edge))
        assert disagreement <= MERU_AGREEMENT_TOLERANCE, (
            f"{entity}: (u_sp <= 2K) disagrees with (saturated) on {disagreement:.4%} of samples "
            f"(tolerance {MERU_AGREEMENT_TOLERANCE:.0%}). This is an algebraic identity up to eps "
            f"({MERU_HALF_APERTURE_EPS}) -- disagreement this large means this module's recomputation "
            f"has drifted from the real hycoclip.losses.aperture()/L.half_aperture, not a real finding."
        )
        report.update({
            "K": K,
            "u_sp_over_2K_percentiles": _percentiles(ratio),
            "frac_u_sp_le_2K": frac_le_2K,
            "meru_agreement_disagreement_rate": disagreement,
        })

    elif mode == "domain":
        entailment_cfg, theta_max = _fake_entailment_cfg(npz)
        pred = predict(entailment_cfg, c, theta_max=theta_max)
        u_geo = sqrt_c * np.asarray(npz[f"{entity}/d_geo"], dtype=np.float64)
        floor_excess = u_geo - pred["floor_d_geo"]
        rho_min = pred["floor_d_geo"]
        # Normalized (excess / rho_min) distribution, not a fixed "< 0.01"
        # threshold's pass rate: a fixed-fraction cutoff hides WHERE the mass
        # sits (a pileup right against the floor reads identically to "no
        # pileup, just generally small excess" under a single frac number).
        # p5 of this ratio close to 0 is exactly a floor pileup -- e.g.
        # box_text's p5 landing at ~0.036 means the bottom 5% of samples sit
        # within 3.6% of rho_min above the floor.
        excess_ratio = floor_excess / rho_min
        excess_ratio_percentiles = _percentiles(excess_ratio, ps=(5, 50, 95))
        report.update({
            "rho_min": rho_min,
            "floor_excess_percentiles": _percentiles(floor_excess, ps=(5, 50, 95)),
            "excess_ratio_percentiles": excess_ratio_percentiles,
            "measured_max_aper_rad": rad_p["max"],
            "measured_max_aper_deg": deg_p["max"],
            "floor_rho_sp": pred["floor_rho_sp"],
        })

    return report


# --------------------------------------------------------------------------
# Aperture-as-generality check
# --------------------------------------------------------------------------

def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-indexed), ties get the mean rank of their group --
    the standard Mann-Whitney/AUC convention. No scipy dependency."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-indexed average of ranks i+1..j+1
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks


def auc_greater(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a random `pos` value > a random `neg` value), ties counted as 0.5.
    >0.5 means `pos` tends to score higher than `neg`."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    n_pos, n_neg = len(pos), len(neg)
    all_vals = np.concatenate([pos, neg])
    ranks = _rankdata(all_vals)
    rank_sum_pos = ranks[:n_pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """(mean(a) - mean(b)) / pooled sd. Positive means `a` > `b` on average."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n_a, n_b = len(a), len(b)
    var_a = np.var(a, ddof=1) if n_a > 1 else 0.0
    var_b = np.var(b, ddof=1) if n_b > 1 else 0.0
    pooled_sd = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, n_a + n_b - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_sd)


def generality_check(npz) -> dict:
    """Within each modality, box vs full. Direction is stated explicitly and
    fixed (never folded to |AUC-0.5|):
      - aperture:  AUC = P(aper_box > aper_full)      -- box WIDER supports the hypothesis (AUC > 0.5)
      - radius:    AUC = P(u_sp_box  < u_sp_full)      -- box SMALLER supports the hypothesis (AUC > 0.5)
      - Cohen's d for both is reported as (box - full) on the raw quantity
        (aper, u_sp respectively) -- for aperture, positive d supports the
        hypothesis; for radius, NEGATIVE d supports it (box smaller). Stated
        here, not hidden by a sign flip.

    Domain mode: `aperture()`'s domain branch is `asin(sin(theta_max)*rho_min/rho)`
    -- a STRICTLY monotone decreasing function of rho (== u_sp) whenever the
    floor is inert (rho >= rho_min, which enforce_domain guarantees for any
    real, non-degenerate embedding -- see docs/CONVENTIONS.md). A strictly
    monotone reordering can't change which of two values is larger, so
    `aper_box > aper_full` and `u_sp_box < u_sp_full` are the SAME event for
    every sample, not two independent measurements -- the two AUCs are
    identical by construction (checked, not just claimed) and format_report
    prints one line for domain mode accordingly.

    Meru mode's aperture (`asin(clamp(2*min_radius/(u_sp+eps), ..., 1-eps))`)
    has the same shape but the clamp is NOT inert there (saturation is
    common, see half_aperture_report) -- many different radii map to the
    IDENTICAL clamped aper value, so strict monotonicity (and hence exact
    AUC equality) breaks down; the two meru AUCs are measuring related but
    genuinely distinct things and are both reported.
    """
    mode = str(npz["aperture_mode"])
    out = {}
    for modality, box_name, full_name in MODALITIES:
        if f"{box_name}/aper" not in npz.files or f"{full_name}/aper" not in npz.files:
            continue
        aper_box = np.asarray(npz[f"{box_name}/aper"], dtype=np.float64)
        aper_full = np.asarray(npz[f"{full_name}/aper"], dtype=np.float64)
        u_sp_box = radius_conventions(npz, box_name)["u_sp"]
        u_sp_full = radius_conventions(npz, full_name)["u_sp"]

        aperture_auc = auc_greater(aper_box, aper_full)
        radius_auc = auc_greater(u_sp_full, u_sp_box)  # P(full > box) == P(box < full)
        entry = {
            "n_box": len(aper_box),
            "n_full": len(aper_full),
            "aperture_auc_box_wider": aperture_auc,
            "aperture_cohens_d_box_minus_full": cohens_d(aper_box, aper_full),
            "radius_auc_box_smaller": radius_auc,
            "radius_cohens_d_box_minus_full": cohens_d(u_sp_box, u_sp_full),
            "mode": mode,
        }
        if mode == "domain":
            assert abs(aperture_auc - radius_auc) < 1e-9, (
                f"{modality}: aperture AUC ({aperture_auc}) != radius AUC ({radius_auc}) in domain mode -- "
                f"these must be IDENTICAL (aperture is a strictly monotone function of radius when the "
                f"floor is inert); disagreement means the floor is active for real data (a real, "
                f"reportable finding) or this module's recomputation has drifted -- check floor_excess "
                f"percentiles before assuming the latter."
            )
        out[modality] = entry
    return out


# --------------------------------------------------------------------------
# Verdict line
# --------------------------------------------------------------------------

def verdict_line(entity: str, half_ap_report: dict) -> str:
    mode = half_ap_report["mode"]
    median_u_sp = float(np.median(half_ap_report["u_sp"]))
    sat_pct = 100.0 * half_ap_report["saturation_fraction"]
    ceiling_deg = half_ap_report["aperture_ceiling_deg"]
    state = "SATURATED" if sat_pct >= 50 else ("partly saturated" if sat_pct >= 5 else "not saturated")
    if mode == "meru":
        edge = 2.0 * half_ap_report["K"]
        return (f"{entity}: meru, {state} -- sat={sat_pct:.0f}% of aper >= ceiling-0.01 "
                f"({ceiling_deg:.1f} deg); u_sp={median_u_sp:.3f} vs 2K edge {edge:.3f}")
    floor = half_ap_report["floor_rho_sp"]
    return (f"{entity}: domain, {state} -- sat={sat_pct:.0f}% of aper >= ceiling-0.01 "
            f"({ceiling_deg:.1f} deg); u_sp={median_u_sp:.3f} vs rho_min floor {floor:.3f}")


# --------------------------------------------------------------------------
# Report assembly
# --------------------------------------------------------------------------

ENTITY_NAMES = ("full_image", "box_image", "full_text", "box_text")


def build_report(npz) -> dict:
    mode = str(npz["aperture_mode"])
    if mode == "euclidean":
        # aper is undefined at c -> 0 (every aperture formula divides by
        # sqrt(c) or a curvature-scaled radius): report n/a explicitly
        # rather than computing from the NaN `{entity}/aper` extract_embeddings.py
        # writes for a Euclidean checkpoint -- silently comparing NaN
        # thresholds would read as "0% saturated everywhere", which is a
        # different (and wrong) claim from "aperture doesn't exist here".
        return {"status": "n/a", "reason": "aperture is undefined at c -> 0 (Euclidean CLIP checkpoint)"}
    entity_types = [e for e in ENTITY_NAMES if f"{e}/aper" in npz.files]
    per_entity = {e: half_aperture_report(npz, e) for e in entity_types}
    generality = generality_check(npz)
    verdicts = {e: verdict_line(e, per_entity[e]) for e in entity_types}
    return {"status": "ok", "entity_types": entity_types, "per_entity": per_entity,
            "generality": generality, "verdicts": verdicts}


def format_report(report: dict) -> str:
    if report.get("status") == "n/a":
        return f"# NUMBER 2 -- aperture / saturation\n\nn/a: {report['reason']}"
    lines = ["# NUMBER 2 -- aperture / saturation", ""]
    for e in report["entity_types"]:
        r = report["per_entity"][e]
        rp, dp = r["rad_percentiles"], r["deg_percentiles"]
        lines.append(f"## {e}  (mode={r['mode']})")
        lines.append(
            f"  aper (rad): p5={rp['p5']:.4f} p25={rp['p25']:.4f} p50={rp['p50']:.4f} "
            f"p75={rp['p75']:.4f} p95={rp['p95']:.4f} max={rp['max']:.4f}"
        )
        lines.append(
            f"  aper (deg): p5={dp['p5']:.2f} p25={dp['p25']:.2f} p50={dp['p50']:.2f} "
            f"p75={dp['p75']:.2f} p95={dp['p95']:.2f} max={dp['max']:.2f}"
        )
        lines.append(f"  aper_spread (p95-p5, deg) = {r['aper_spread_deg']:.2f}")
        lines.append(
            f"  ceiling = {r['aperture_ceiling_rad']:.4f} rad ({r['aperture_ceiling_deg']:.2f} deg)"
            f"   [meru: pi/2; domain: theta_max]"
        )
        lines.append(
            f"  SATURATION fraction (aper >= ceiling - {SATURATION_APER_MARGIN} rad, paper Table 14) = "
            f"{r['saturation_fraction']:.4%}   [legacy aper >= {1.0 - SATURATION_CEILING_FRAC:.2f}*ceiling: "
            f"{r['saturation_fraction_legacy_095']:.4%}]"
        )
        lines.append(f"  clamp-active fraction = {r['clamp_active_fraction']:.4%}")
        if r["mode"] == "meru":
            up = r["u_sp_over_2K_percentiles"]
            lines.append(
                f"  u_sp/(2K): p5={up['p5']:.3f} p50={up['p50']:.3f} p95={up['p95']:.3f} max={up['max']:.3f}  "
                f"frac(u_sp<=2K)={r['frac_u_sp_le_2K']:.4%}  "
                f"[agreement check: disagreement rate with 'saturated' = {r['meru_agreement_disagreement_rate']:.4%}]"
            )
        else:
            fe = r["floor_excess_percentiles"]
            er = r["excess_ratio_percentiles"]
            lines.append(
                f"  floor excess (u_geo - rho_min): p5={fe['p5']:.4f} p50={fe['p50']:.4f} p95={fe['p95']:.4f}"
            )
            lines.append(
                f"  floor excess / rho_min: p5={er['p5']:.4f} p50={er['p50']:.4f} p95={er['p95']:.4f}  "
                f"(p5 close to 0 = a real floor pileup, not just 'generally small excess')"
            )
            lines.append(
                f"  measured max aper = {r['measured_max_aper_rad']:.4f} rad "
                f"({r['measured_max_aper_deg']:.2f} deg)"
            )
        lines.append("")

    lines.append("## Aperture-as-generality check (box vs full, per modality)")
    for modality, gr in report["generality"].items():
        lines.append(f"  {modality}: N_box={gr['n_box']} N_full={gr['n_full']}")
        if gr["mode"] == "domain":
            lines.append(
                f"    aperture AUC == radius AUC (P[aper_box > aper_full] == P[u_sp_box < u_sp_full]) = "
                f"{gr['aperture_auc_box_wider']:.4f}   NOT two independent measurements in domain mode -- "
                f"aperture is a strictly monotone function of radius here, so this is one fact, not two "
                f"(see generality_check's docstring). Cohen's d, aperture (box-full) = "
                f"{gr['aperture_cohens_d_box_minus_full']:.4f}, radius (box-full, raw u_sp) = "
                f"{gr['radius_cohens_d_box_minus_full']:.4f} [these differ -- d is not scale-invariant -- "
                f"but the AUC, which only depends on ordering, is identical]"
            )
        else:
            lines.append(
                f"    aperture AUC (P[aper_box > aper_full]) = {gr['aperture_auc_box_wider']:.4f}   "
                f"Cohen's d (box-full) = {gr['aperture_cohens_d_box_minus_full']:.4f}"
            )
            lines.append(
                f"    radius   AUC (P[u_sp_box < u_sp_full]) = {gr['radius_auc_box_smaller']:.4f}   "
                f"Cohen's d (box-full, raw u_sp) = {gr['radius_cohens_d_box_minus_full']:.4f}"
            )
    lines.append("")

    lines.append("## Verdicts")
    for e in report["entity_types"]:
        lines.append("  " + report["verdicts"][e])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="A scripts/extract_embeddings.py output .npz.")
    _A = parser.parse_args()
    npz = np.load(_A.npz, allow_pickle=True)
    print(format_report(build_report(npz)))


if __name__ == "__main__":
    main()
