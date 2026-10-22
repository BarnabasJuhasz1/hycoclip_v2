"""
cross_text raw / len-matched / len-residualized triple -- the Number 4
sensitivity checks for prompt-length confounding, for a text-text pair whose
parent and child are DIFFERENT entity types (box_text -> full_text), which
`directed.number4_report`'s own `length_controls` path skips (it only handles
parent_entity == child_entity).

Reconstructs the m-series table in output_validation/number4_report.md /
number4_results.json (whose generating script is not in the repo) from
`geometry_report.directed`'s own primitives, verified to reproduce every m0
cross_text number to the last stored digit and all 66 stored verdict strings:
  - radius is u_geo = sqrt(c) * d_geo  (= asinh(sqrt(c) * rho_sp))
  - two entity types -> concatenate, then `delta_pair_stat` (same as number4_report)
  - len-matched: `length_matched_mask` (|delta tokens| <= 3) on the pairs
  - len-residualized: `residualize` PER ENTITY TYPE over its full array,
    not pooled across the two types
  - MDE: `plant_mde`, 1000 replicates, seed = seed + 1
  - verdict: `verdict_with_mde` below ("nominal, below MDE" only for z > +thresh)
"""
from __future__ import annotations

import numpy as np

from geometry_report.directed import (
    Z_THRESH,
    delta_pair_stat,
    length_matched_mask,
    plant_mde,
    residualize,
)

VARIANTS = ("raw", "length_matched", "length_residualized")


def u_geo(npz, entity: str) -> np.ndarray:
    """sqrt(c) * d_geo; d_geo itself at c -> 0 (Euclidean CLIP)."""
    c = float(npz["curv"])
    d = np.asarray(npz[f"{entity}/d_geo"], dtype=np.float64)
    return np.sqrt(c) * d if c > 0 else d


def cross_entity_stat(parent_r: np.ndarray, child_r: np.ndarray, R: int = 10000, seed: int = 0,
                      mde_replicates: int = 1000) -> dict:
    """Number 4 on already-paired radii (row i of parent_r pairs with row i of child_r)."""
    parent_r = np.asarray(parent_r, dtype=np.float64)
    child_r = np.asarray(child_r, dtype=np.float64)
    n = len(parent_r)
    st = delta_pair_stat(np.concatenate([parent_r, child_r]), np.arange(n), np.arange(n, 2 * n), R=R, seed=seed)
    st["degenerate"] = bool(st["null_std"] == 0)
    if mde_replicates:
        st["mde"] = plant_mde(parent_r, child_r, st["null_mean"], st["null_std"], st["delta"],
                              n_replicates=mde_replicates, seed=seed + 1)
    st["verdict"] = verdict_with_mde(st)
    return st


def verdict_with_mde(st: dict, z_thresh: float = Z_THRESH) -> str:
    z, d, sd, raw = st["z"], st["delta"], st["null_std"], st["frac_correct"]
    m = st.get("mde", {})
    mde = m.get("mde_delta_pair") if m.get("achievable") else None
    ms = f", MDE={mde * 100:.2f} pp" if mde is not None else ", MDE=n/a"
    if sd == 0 and raw in (0.0, 1.0):
        return "degenerate: modality separation, not a pair-specific test"
    if z < -z_thresh:
        return (f"REVERSED ordering (child closer to origin than its own parent) "
                f"(z={z:.2f}, Delta={d * 100:+.2f} pp{ms})")
    if z > z_thresh and mde is not None and abs(d) < mde:
        return f"nominal, below MDE (underpowered) (z={z:.2f}, Delta={d * 100:+.2f} pp{ms})"
    if z > z_thresh:
        return f"detected (correct direction) (z={z:.2f}, Delta={d * 100:+.2f} pp{ms})"
    return f"bounded absence (|z|={abs(z):.2f} < {z_thresh}{ms})"


def length_triple(parent_r, child_r, parent_tok, child_tok, parent_resid, child_resid,
                  R: int = 10000, seed: int = 0, mde_replicates: int = 1000) -> dict:
    """raw / len-matched / len-residualized on paired arrays. `*_resid` are the
    already-residualized radii (residualize each entity type over its own
    full array BEFORE pairing -- see module docstring)."""
    out = {"raw": cross_entity_stat(parent_r, child_r, R, seed, mde_replicates)}
    keep = length_matched_mask(parent_tok, child_tok)
    if keep.sum() >= 10:
        out["length_matched"] = cross_entity_stat(parent_r[keep], child_r[keep], R, seed, mde_replicates)
        out["length_matched"]["n_dropped"] = int((~keep).sum())
    else:
        out["length_matched"] = {"skipped": True, "reason": f"only {int(keep.sum())} length-matched pairs"}
    out["length_residualized"] = cross_entity_stat(parent_resid, child_resid, R, seed, mde_replicates)
    return out


def cross_text_report(npz, R: int = 10000, seed: int = 0, mde_replicates: int = 1000) -> dict:
    pe = str(npz["pair/cross_text/parent_entity"])
    ce = str(npz["pair/cross_text/child_entity"])
    pi = np.asarray(npz["pair/cross_text/parent_idx"], dtype=np.int64)
    ci = np.asarray(npz["pair/cross_text/child_idx"], dtype=np.int64)
    rp, rc = u_geo(npz, pe), u_geo(npz, ce)
    tp = np.asarray(npz[f"{pe}/token_len"], dtype=np.int64)
    tc = np.asarray(npz[f"{ce}/token_len"], dtype=np.int64)
    return length_triple(rp[pi], rc[ci], tp[pi], tc[ci], residualize(rp, tp)[pi], residualize(rc, tc)[ci],
                         R=R, seed=seed, mde_replicates=mde_replicates)


TSV_COLUMNS = ("arm", "variant", "raw_rate", "null_mean", "null_sd", "delta_pp", "z", "n",
               "median_gap", "MDE_pp", "verdict")
_VARIANT_LABEL = {"raw": "raw", "length_matched": "len-matched", "length_residualized": "len-resid"}


def tsv_rows(arm: str, triple: dict) -> list[list[str]]:
    rows = []
    for v in VARIANTS:
        st = triple[v]
        if st.get("skipped"):
            rows.append([arm, _VARIANT_LABEL[v]] + ["NA"] * 8 + [f"skipped: {st['reason']}"])
            continue
        m = st.get("mde", {})
        mde_pp = f"{m['mde_delta_pair'] * 100:.2f}" if m.get("achievable") else "NA"
        rows.append([arm, _VARIANT_LABEL[v], f"{st['frac_correct']:.4f}", f"{st['null_mean']:.4f}",
                     f"{st['null_std']:.4f}", f"{st['delta'] * 100:+.2f}", f"{st['z']:.2f}", str(st["n"]),
                     f"{st['median_gap']:+.4f}", mde_pp, st["verdict"]])
    return rows
