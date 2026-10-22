#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Directed-cone violation rates for every directed pair type in a
`scripts/extract_embeddings.py` .npz cache. Reads ONLY the .npz (no model,
no checkpoint, no train_config): `curv`, each pair's `parent_entity`/
`child_entity`/`parent_idx`/`child_idx`, and each entity's `spatial`/`aper`.
The real `hycoclip.lorentz.oxy_angle` is called on the cached (float64,
post-exp_map0) spatial vectors -- this module never reimplements the angle
formula. float64 throughout.

For a directed pair (parent, child) -- parent = the more general entity,
child = the more specific one (see hycoclip/probe_sets.py's grit_native
direction check) -- two violation rates, always reported together:

    viol_p2c = fraction with Xi(parent, child) > aper(parent)
        -- the REAL positive-hinge condition (hycoclip.losses.entailment_loss's
        `clamp(oxy_angle(parent,child) - aperture(parent), min=0)`, before
        the `.mean()`): child falls OUTSIDE parent's cone. Genuine directed
        structure means this is LOW (child usually falls inside).
    viol_c2p = fraction with Xi(child, parent) > aper(child)
        -- the REAL "reversed" negative-slack condition
        (`hycoclip.losses.negative_slack("reversed", ...)`'s own
        `oxy_angle(ch,p) - aper(ch)`, before comparing to gamma): parent
        falls OUTSIDE child's (narrower, more specific) cone. Genuine
        directed structure means this is HIGH (parent essentially never
        falls inside the more specific child's cone).

Two threshold conventions, always in separate, clearly labelled columns:

  eta=1 ("exact geometric boundary"): compares Xi directly against each
      entity's RAW aper -- exactly the `{entity}/aper` field already in the
      .npz (theta_max_for_aper=1.0 for meru mode's entity-level aper, the
      live annealed value for domain mode -- see docs/CONVENTIONS.md). This
      is the geometry-only quantity, independent of the meru-mode 0.7/1.2
      inter-/intra-modal multiplier `hycoclip.losses.entailment_loss` scales
      the SAME raw aper by before comparing it in the real training loss --
      the paper's Table 7/13-style numbers are reported in this convention,
      so these are the numbers comparable to that table.
  "at trained slack": compares Xi against the aperture threshold the real
      training loss actually used for THIS pair's positive-term hinge --
      `aper * meru_global_thresh` (0.7) or `aper * meru_local_thresh` (1.2)
      for meru mode (kind looked up from `hycoclip.diagnostics.PAIR_TYPES`,
      the real source, for the four canonical HyCoCLIP pairs only -- N/A for
      any other pair type in meru mode); for domain mode this is IDENTICAL
      to eta=1 by construction (domain's aperture() has no separate raw/
      scaled split -- `global_theta == local_theta == theta_max` always, see
      `hycoclip.losses.entailment_loss`), reported anyway for a consistent
      table shape, not because it carries new information there.
  Deliberately NOT `cfg.negatives.gamma`: gamma is a separate additive slack
  used only inside the negative-PAIR loss term (for negatives-enabled arms),
  orthogonal to the entailment-cone boundary this module measures, and
  undefined for arms with `negatives.mode == "none"` (including M0) -- using
  it here would make "trained slack" mean something different per arm and
  undefined for the M0 sanity check below.

The paper's Number 3 (Sec. 7.5, Table 14) is the eta=1 pair of rates ONLY, and
its stated purpose is "so trivially satisfied constraints are visible": a low
viol_p2c under a parent cone that is already a half-space (aper saturated at
pi/2) is "near-trivial containment, not learned order" (Sec. 5.2), and a
viol_c2p near 100% is "a directionality check rather than evidence for or
against hierarchy" (a modality norm offset produces it too). So every column
also reports `parent_sat` / `child_sat` -- the fraction of parent / child
apertures with omega >= pi/2 - 0.01 (Table 14's saturation definition, an
absolute half-space test, so it is 0 for a domain-mode cone capped at
theta_max < pi/2) -- and the verdict calls a low viol_p2c "trivial" whenever
the parent cone is saturated, never "directed structure detected".

Derived per pair, per column: `directionality = viol_c2p - viol_p2c`, with a
shuffle null (child re-paired to a uniformly random parent within the SAME
two entity-type pools, R draws -- `--R`, default 2000) giving `delta`
(observed minus null mean) and `z` (delta / null std) -- isolating the
pairing-specific signal from whatever baseline gap the two entity types'
aperture/radius distributions
would produce even under a wrong pairing.

Sanity check (not a hard assert -- this module must also work on non-M0
checkpoints): per the paper's Table 13 for HyCoCLIP, M0 (meru mode) should
show text aperture saturated at 100%, text_image viol_p2c (t->i) ~0.4%,
viol_c2p (i->t) ~100%, at eta=1. Printed as a flagged deviation, not
silently passed over, whenever a meru-mode text_image pair is present.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from loguru import logger

from hycoclip import lorentz as L
from hycoclip.diagnostics import PAIR_TYPES as _MERU_PAIR_TYPES

# Pair-kind lookup for the meru-mode trained-slack multiplier -- taken
# directly from the real hycoclip.diagnostics.PAIR_TYPES (the same table
# hycoclip/probe_sets.py's grit_native pairs are built from), never
# hand-duplicated.
_CANONICAL_PAIR_KIND = {name: thresh_field for name, _, _, thresh_field in _MERU_PAIR_TYPES}

LOW = 0.05
HIGH = 0.95
Z_DETECT = 1.6
# Table 14: "Saturation is defined by omega >= pi/2 - 0.01" -- a half-space cone.
HALF_SPACE_MARGIN = 0.01
PARENT_SATURATED = 0.5   # majority of parent cones are half-spaces

VERDICT_TABLE_TEXT = """  p2c low, parent cone saturated (>=50% at pi/2) -> "trivial: parent cone is a half-space"
  both < 5%                       -> "vacuous: cones contain everything"
  both > 95%                      -> "active, unmet: neither cone contains the other"
  p2c low, c2p high, z > 1.6      -> "directed structure detected"
  otherwise                       -> "misaligned\""""

# M0/Table 13 sanity-check tolerances (percentage points) -- loose ("roughly
# reproduce"), since these compare a live extraction against a paper table,
# not two runs of the same code.
_TABLE13_TEXT_IMAGE_P2C_PCT = 0.4
_TABLE13_TEXT_IMAGE_C2P_PCT = 100.0
_TABLE13_TOLERANCE_PCT = 10.0


def _pair_names(npz) -> list[str]:
    names = []
    for f in npz.files:
        if f.startswith("pair/") and f.endswith("/parent_entity"):
            names.append(f[len("pair/"):-len("/parent_entity")])
    return sorted(names)


def _load_pair(npz, pair_name: str):
    parent_entity = str(npz[f"pair/{pair_name}/parent_entity"])
    child_entity = str(npz[f"pair/{pair_name}/child_entity"])
    p_idx = np.asarray(npz[f"pair/{pair_name}/parent_idx"], dtype=np.int64)
    c_idx = np.asarray(npz[f"pair/{pair_name}/child_idx"], dtype=np.int64)
    parent_spatial = torch.as_tensor(np.asarray(npz[f"{parent_entity}/spatial"], dtype=np.float64))[p_idx]
    child_spatial = torch.as_tensor(np.asarray(npz[f"{child_entity}/spatial"], dtype=np.float64))[c_idx]
    parent_aper = torch.as_tensor(np.asarray(npz[f"{parent_entity}/aper"], dtype=np.float64))[p_idx]
    child_aper = torch.as_tensor(np.asarray(npz[f"{child_entity}/aper"], dtype=np.float64))[c_idx]
    return parent_entity, child_entity, parent_spatial, child_spatial, parent_aper, child_aper


def _trained_slack_multiplier(npz, pair_name: str) -> float | None:
    mode = str(npz["aperture_mode"])
    if mode == "domain":
        return 1.0  # theta_max is already baked into the stored per-entity aper; see module docstring
    kind = _CANONICAL_PAIR_KIND.get(pair_name)
    if kind is None:
        return None  # not one of the four canonical HyCoCLIP pairs -- no real per-kind multiplier exists
    return float(npz["meru_global_thresh"]) if kind == "global_thresh" else float(npz["meru_local_thresh"])


def violation_fractions(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, multiplier: float) -> tuple:
    Xi_p2c = L.oxy_angle(parent_spatial, child_spatial, curv_t)
    Xi_c2p = L.oxy_angle(child_spatial, parent_spatial, curv_t)
    viol_p2c = Xi_p2c > parent_aper * multiplier
    viol_c2p = Xi_c2p > child_aper * multiplier
    return viol_p2c, viol_c2p


def shuffle_null(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, multiplier: float,
                  R: int = 10000, chunk: int = 500, seed: int = 0) -> torch.Tensor:
    """R independent random re-pairings of child to parent (within the same
    two entity-type pools), giving a null distribution of `directionality =
    viol_c2p - viol_p2c`. Processed in chunks to bound memory regardless of
    how large N (the pair's sample count) is."""
    n = parent_spatial.shape[0]
    g = torch.Generator().manual_seed(seed)
    deltas = torch.empty(R, dtype=torch.float64)
    done = 0
    while done < R:
        b = min(chunk, R - done)
        perms = torch.stack([torch.randperm(n, generator=g) for _ in range(b)])  # (b, n)
        cs = child_spatial[perms]          # (b, n, D)
        ca = child_aper[perms]             # (b, n)
        ps = parent_spatial.unsqueeze(0).expand(b, n, parent_spatial.shape[-1])
        pa = parent_aper.unsqueeze(0).expand(b, n)
        Xi_p2c = L.oxy_angle(ps, cs, curv_t)   # (b, n)
        Xi_c2p = L.oxy_angle(cs, ps, curv_t)   # (b, n)
        v_p2c = (Xi_p2c > pa * multiplier).double().mean(dim=1)
        v_c2p = (Xi_c2p > ca * multiplier).double().mean(dim=1)
        deltas[done:done + b] = v_c2p - v_p2c
        done += b
    return deltas


def verdict(p2c_frac: float, c2p_frac: float, z: float, parent_sat: float = 0.0) -> str:
    if p2c_frac < LOW and parent_sat >= PARENT_SATURATED:
        return "trivial: parent cone is a half-space (low p2c is near-trivial containment, not order)"
    if p2c_frac < LOW and c2p_frac < LOW:
        return "vacuous: cones contain everything"
    if p2c_frac > HIGH and c2p_frac > HIGH:
        return "active, unmet: neither cone contains the other"
    if p2c_frac < LOW and c2p_frac > HIGH and z > Z_DETECT:
        return "directed structure detected"
    return "misaligned"


def half_space_fraction(aper, multiplier: float) -> float:
    """Fraction of cones at Table 14's saturation, omega >= pi/2 - 0.01, for the
    threshold actually compared against (aper * multiplier)."""
    return float(((aper * multiplier) >= math.pi / 2 - HALF_SPACE_MARGIN).double().mean())


def _column_stats(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, multiplier: float,
                   R: int, seed: int) -> dict:
    viol_p2c, viol_c2p = violation_fractions(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, multiplier)
    p2c_frac = float(viol_p2c.double().mean())
    c2p_frac = float(viol_c2p.double().mean())
    parent_sat = half_space_fraction(parent_aper, multiplier)
    child_sat = half_space_fraction(child_aper, multiplier)
    observed_directionality = c2p_frac - p2c_frac

    null = shuffle_null(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, multiplier, R=R, seed=seed)
    null_mean = float(null.mean())
    null_std = float(null.std()) if R > 1 else 0.0
    delta = observed_directionality - null_mean
    z = delta / null_std if null_std > 0 else float("inf") if delta != 0 else 0.0

    return {
        "multiplier": multiplier,
        "R": R,
        "viol_p2c": p2c_frac,
        "viol_c2p": c2p_frac,
        "parent_sat": parent_sat,
        "child_sat": child_sat,
        "directionality": observed_directionality,
        "null_mean": null_mean,
        "null_std": null_std,
        "delta": delta,
        "z": z,
        "verdict": verdict(p2c_frac, c2p_frac, z, parent_sat),
    }


def pair_report(npz, pair_name: str, R: int = 2000, seed: int = 0) -> dict:
    parent_entity, child_entity, parent_spatial, child_spatial, parent_aper, child_aper = _load_pair(npz, pair_name)
    curv_t = torch.tensor(float(npz["curv"]), dtype=torch.float64)
    n = parent_spatial.shape[0]

    eta1 = _column_stats(parent_spatial, child_spatial, parent_aper, child_aper, curv_t, 1.0, R, seed)

    trained_multiplier = _trained_slack_multiplier(npz, pair_name)
    if trained_multiplier is not None:
        trained = _column_stats(parent_spatial, child_spatial, parent_aper, child_aper, curv_t,
                                 trained_multiplier, R, seed + 1)
    else:
        trained = None

    return {
        "pair_name": pair_name,
        "parent_entity": parent_entity,
        "child_entity": child_entity,
        "n": n,
        "R": R,
        "eta1": eta1,
        "trained_slack": trained,
    }


def build_report(npz, R: int = 2000, seed: int = 0) -> dict:
    mode = str(npz["aperture_mode"])
    if mode == "euclidean":
        # aper is undefined at c -> 0 (see hycoclip.losses.aperture -- every
        # branch divides by sqrt(c) or a curvature-scaled radius); Xi itself
        # (hycoclip.lorentz.oxy_angle) also divides by curv. Report n/a
        # rather than silently comparing NaN thresholds (which would read as
        # "0% violation everywhere" -- a different, wrong claim).
        return {"status": "n/a", "reason": "aperture and Xi=oxy_angle are undefined at c -> 0 "
                                            "(Euclidean CLIP checkpoint)", "aperture_mode": mode}
    pairs = {name: pair_report(npz, name, R=R, seed=seed) for name in _pair_names(npz)}
    return {"status": "ok", "pairs": pairs, "aperture_mode": mode}


def _table13_check(report: dict) -> str | None:
    pr = report["pairs"].get("text_image")
    if pr is None or report["aperture_mode"] != "meru":
        return None
    p2c_pct = 100.0 * pr["eta1"]["viol_p2c"]
    c2p_pct = 100.0 * pr["eta1"]["viol_c2p"]
    dev_p2c = abs(p2c_pct - _TABLE13_TEXT_IMAGE_P2C_PCT)
    dev_c2p = abs(c2p_pct - _TABLE13_TEXT_IMAGE_C2P_PCT)
    ok = dev_p2c <= _TABLE13_TOLERANCE_PCT and dev_c2p <= _TABLE13_TOLERANCE_PCT
    status = "OK" if ok else "DEVIATES -- check the extraction, not HyCoCLIP"
    return (
        f"M0/Table 14 sanity check (meru mode, text_image, eta=1): expected t->i(p2c) ~"
        f"{_TABLE13_TEXT_IMAGE_P2C_PCT}%, i->t(c2p) ~{_TABLE13_TEXT_IMAGE_C2P_PCT}% (tolerance "
        f"+-{_TABLE13_TOLERANCE_PCT}pp) -- measured p2c={p2c_pct:.2f}%, c2p={c2p_pct:.2f}%  [{status}]"
    )


def format_report(report: dict) -> str:
    if report.get("status") == "n/a":
        return f"# Directed-cone violation rates\n\nn/a: {report['reason']}"
    lines = ["# Directed-cone violation rates", "", "Verdict rule table:", VERDICT_TABLE_TEXT, ""]
    for pair_name, pr in report["pairs"].items():
        lines.append(f"## {pair_name}  (parent={pr['parent_entity']}, child={pr['child_entity']}, "
                     f"N={pr['n']}, R={pr['R']})")
        e = pr["eta1"]
        lines.append(
            f"  eta=1 [paper]  : viol_p2c={e['viol_p2c']:.2%}  viol_c2p={e['viol_c2p']:.2%}  "
            f"parent_sat(pi/2)={e['parent_sat']:.1%}  child_sat(pi/2)={e['child_sat']:.1%}  -> {e['verdict']}"
        )
        lines.append(
            f"    [extra, not in paper] directionality={e['directionality']:+.4f}  "
            f"(null {e['null_mean']:+.4f}+-{e['null_std']:.4f}, delta={e['delta']:+.4f}, z={e['z']:.2f})"
        )
        t = pr["trained_slack"]
        if t is None:
            lines.append("  at trained slack: N/A (not one of the four canonical HyCoCLIP pairs in meru mode)")
        else:
            lines.append(
                f"  at trained slack (x{t['multiplier']:.3f}) [extra]: viol_p2c={t['viol_p2c']:.2%}  "
                f"viol_c2p={t['viol_c2p']:.2%}  parent_sat(pi/2)={t['parent_sat']:.1%}  "
                f"(z={t['z']:.2f})  -> {t['verdict']}"
            )
        lines.append("")

    check = _table13_check(report)
    if check is not None:
        lines.append(check)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="A scripts/extract_embeddings.py output .npz.")
    parser.add_argument("--R", type=int, default=2000, help="Shuffle-null repetitions.")
    parser.add_argument("--seed", type=int, default=0)
    _A = parser.parse_args()
    npz = np.load(_A.npz, allow_pickle=True)
    report = build_report(npz, R=_A.R, seed=_A.seed)
    print(format_report(report))


if __name__ == "__main__":
    main()
