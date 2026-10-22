"""
Deep-hierarchy radial monotonicity probe: six text entities per record,

    H1 < H2 < H3 < H4 < box_text < full_text        (H1 = most general)

drawn from HyperHi5 (GRIT box captions with a generated 4-level abstraction
chain; see scripts/deep_hierarchy_probe.py for the record construction), and
the same question Number 4 asks of a single directed pair -- does the more
general entity sit closer to the origin -- asked of the whole chain.

Radius is u_geo = sqrt(c) * d_geo = asinh(sqrt(c) * rho_sp), as in
geometry_report/cross_text_len.py.

Statistics, each for the raw radius and for a length-residualized radius
(`directed.residualize` of radius on token count, PER LEVEL over that level's
full array -- exactly the cross_text len-resid recipe; note this removes each
level's mean radius, so the residualized variant tests within-record
co-ordering beyond what each level's own mean + length slope explains, not
the between-level mean ordering):

  - median radius per level
  - pairwise: for each of the 15 pairs i < j, P[r_i < r_j] against Number 4's
    pairing-shuffle null, z, and the plant-and-repermute MDE
    (`cross_text_len.cross_entity_stat`, i.e. the Number 4 machinery verbatim)
  - per-record Spearman rho between level index (1..6) and radius; median and
    IQR across records
  - strict-chain rate: fraction of records with r_1 < r_2 < ... < r_6

The chain rate and median Spearman are record-level statistics over six
columns, so they get the natural 6-column generalization of Number 4's null:
each of R draws independently permutes every column except H1 across records
(each level's marginal is preserved exactly; only which H2/H3/.../full values
land in the same record is randomized). The strict-chain MDE is
`directed.simulate_mde` (independent Bernoulli records vs. the measured
null) -- that model is correct here, unlike for Number 4's pairs, because
each record is a distinct GRIT sample (one box per key), so records share no
entity and are not clustered.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from geometry_report.cross_text_len import cross_entity_stat, u_geo
from geometry_report.directed import Z_THRESH, residualize, simulate_mde

LEVELS = ("H1", "H2", "H3", "H4", "box_text", "full_text")
PAIRS = tuple((i, j) for i in range(len(LEVELS)) for j in range(i + 1, len(LEVELS)))


def radius_matrix(npz, residualized: bool = False) -> np.ndarray:
    cols = []
    for lv in LEVELS:
        r = u_geo(npz, lv)
        if residualized:
            r = residualize(r, np.asarray(npz[f"{lv}/token_len"], dtype=np.int64))
        cols.append(r)
    return np.stack(cols, axis=1)   # (n, 6), row = record, column = level


def _spearman_rows(X: np.ndarray, exact_ties: bool = True) -> np.ndarray:
    """Spearman rho between level index and radius, per row (last axis).
    Average ranks for ties, then Pearson on ranks -- the exact definition.
    `exact_ties=False` uses ordinal ranks (argsort of argsort), identical
    whenever a row has no tied radii -- used inside the null, where the
    permuted rows are continuous float radii of six distinct strings."""
    ranks = rankdata(X, axis=-1) if exact_ties else np.argsort(np.argsort(X, axis=-1), axis=-1) + 1.0
    idx = np.arange(1, X.shape[-1] + 1, dtype=np.float64)
    rc = ranks - ranks.mean(axis=-1, keepdims=True)
    ic = idx - idx.mean()
    denom = np.sqrt((rc ** 2).sum(axis=-1) * (ic ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (rc * ic).sum(axis=-1) / denom, 0.0)


def _chain_rows(X: np.ndarray) -> np.ndarray:
    return np.all(np.diff(X, axis=-1) > 0, axis=-1)   # strict: a tie breaks the chain


def record_null(X: np.ndarray, R: int = 10000, seed: int = 0) -> dict:
    """Column-permutation null for the record-level statistics (see module docstring)."""
    rng = np.random.default_rng(seed)
    n, k = X.shape
    chain = np.empty(R, dtype=np.float64)
    sp_med = np.empty(R, dtype=np.float64)
    chunk = max(1, min(R, int(2e6 // max(n * k, 1))))
    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        m = hi - lo
        perms = np.argsort(rng.random((m, k - 1, n)), axis=-1)          # (m, k-1, n)
        Xp = np.empty((m, n, k), dtype=np.float64)
        Xp[:, :, 0] = X[None, :, 0]
        for j in range(1, k):
            Xp[:, :, j] = X[perms[:, j - 1, :], j]
        chain[lo:hi] = _chain_rows(Xp).mean(axis=1)
        sp_med[lo:hi] = np.median(_spearman_rows(Xp, exact_ties=False), axis=1)
    return {"chain": chain, "spearman_median": sp_med}


def _z(obs: float, null: np.ndarray) -> tuple[float, float, float]:
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    d = obs - mu
    return mu, sd, (d / sd if sd > 0 else (float("inf") if d != 0 else 0.0))


def _record_verdict(z: float, delta: float, mde: float | None, z_thresh: float = Z_THRESH,
                    rate: bool = True) -> str:
    """`rate=False` for a non-rate statistic (median Spearman): Delta in its own units, not pp."""
    ms = f", MDE={mde * 100:.2f} pp" if mde is not None else ""
    ds = f"{delta * 100:+.2f} pp" if rate else f"{delta:+.3f}"
    if z < -z_thresh:
        return f"REVERSED (z={z:.2f}, Delta={ds}{ms})"
    if z > z_thresh and mde is not None and abs(delta) < mde:
        return f"nominal, below MDE (underpowered) (z={z:.2f}, Delta={ds}{ms})"
    if z > z_thresh:
        return f"detected (correct direction) (z={z:.2f}, Delta={ds}{ms})"
    return f"bounded absence (|z|={abs(z):.2f} < {z_thresh}{ms})"


def variant_report(X: np.ndarray, R: int = 10000, seed: int = 0, mde_replicates: int = 1000) -> dict:
    n = X.shape[0]
    out = {"n": n, "median_radius": {lv: float(np.median(X[:, i])) for i, lv in enumerate(LEVELS)}}

    out["pairwise"] = {}
    for i, j in PAIRS:
        st = cross_entity_stat(X[:, i], X[:, j], R=R, seed=seed, mde_replicates=mde_replicates)
        out["pairwise"][f"{LEVELS[i]}<{LEVELS[j]}"] = st

    null = record_null(X, R=R, seed=seed)

    sp = _spearman_rows(X)
    sp_med = float(np.median(sp))
    q25, q75 = (float(v) for v in np.percentile(sp, [25, 75]))
    mu, sd, z = _z(sp_med, null["spearman_median"])
    out["spearman"] = {"median": sp_med, "q25": q25, "q75": q75, "iqr": q75 - q25, "mean": float(sp.mean()),
                       "null_mean": mu, "null_std": sd, "z": z, "R": R,
                       "verdict": _record_verdict(z, sp_med - mu, None, rate=False)}

    chain = float(_chain_rows(X).mean())
    mu, sd, z = _z(chain, null["chain"])
    mde = simulate_mde(mu, sd, n) if sd > 0 else {"achievable": False}
    mde_val = mde["mde"] if mde.get("achievable") else None
    out["strict_chain"] = {"rate": chain, "n_chains": int(round(chain * n)), "null_mean": mu, "null_std": sd,
                           "delta": chain - mu, "z": z, "R": R, "mde": mde,
                           "verdict": _record_verdict(z, chain - mu, mde_val)}
    return out


def build_report(npz, R: int = 10000, seed: int = 0, mde_replicates: int = 1000) -> dict:
    return {
        "curv": float(npz["curv"]),
        "checkpoint_iteration": int(npz["checkpoint_iteration"]),
        "checkpoint_path": str(npz["checkpoint_path"]),
        "median_token_len": {lv: float(np.median(npz[f"{lv}/token_len"])) for lv in LEVELS},
        "raw": variant_report(radius_matrix(npz, False), R, seed, mde_replicates),
        "len_resid": variant_report(radius_matrix(npz, True), R, seed, mde_replicates),
    }


def format_report(rep: dict, arm: str = "") -> str:
    L = [f"# deep_hierarchy_probe {arm}".rstrip(), "",
         f"checkpoint: {rep['checkpoint_path']} (iter {rep['checkpoint_iteration']})  curv={rep['curv']:.4f}",
         "radius: u_geo = asinh(sqrt(c)*rho_sp); levels H1 (most general) .. H4, box_text, full_text",
         "median token_len: " + "  ".join(f"{lv}={v:g}" for lv, v in rep["median_token_len"].items()), ""]
    for vname, title in (("raw", "RAW"), ("len_resid", "LENGTH-RESIDUALIZED (per level, radius ~ 1 + token_len)")):
        v = rep[vname]
        L.append(f"==================== {title}  (n={v['n']}) ====================")
        L.append("median radius: " + "  ".join(f"{lv}={r:+.4f}" for lv, r in v["median_radius"].items()))
        L.append("")
        L.append("pairwise P[r_i < r_j]  (Number 4 pairing-shuffle null, plant-and-repermute MDE)")
        for name, st in v["pairwise"].items():
            mde = st["mde"]["mde_delta_pair"] * 100 if st["mde"].get("achievable") else float("nan")
            L.append(f"  {name:22s} raw={st['frac_correct']:.4f}  null={st['null_mean']:.4f}+-{st['null_std']:.4f}  "
                     f"Delta={st['delta'] * 100:+6.2f}pp  z={st['z']:7.2f}  gap={st['median_gap']:+.4f}  "
                     f"MDE={mde:.2f}pp  -> {st['verdict'].split(' (')[0]}")
        s = v["spearman"]
        L.append("")
        L.append(f"Spearman(level, radius) per record: median={s['median']:+.3f}  IQR=[{s['q25']:+.3f}, {s['q75']:+.3f}] "
                 f"(width {s['iqr']:.3f})  mean={s['mean']:+.3f}")
        L.append(f"  median vs column-permutation null {s['null_mean']:+.3f}+-{s['null_std']:.3f}  z={s['z']:.2f}")
        c = v["strict_chain"]
        L.append(f"strict chain H1<H2<H3<H4<box<full: rate={c['rate']:.4f} ({c['n_chains']}/{v['n']})  "
                 f"null={c['null_mean']:.4f}+-{c['null_std']:.4f}  Delta={c['delta'] * 100:+.2f}pp  z={c['z']:.2f}")
        m = c["mde"]
        if m.get("achievable"):
            L.append(f"  MDE (strict-chain rate, n={v['n']}, 80% power, |z|>{Z_THRESH}) = {m['mde'] * 100:.2f} pp")
        else:
            L.append(f"  MDE not achievable at n={v['n']} (max power {m.get('power_at_max', float('nan')):.2f})")
        L.append(f"  -> {c['verdict']}")
        L.append("")
    return "\n".join(L)


TSV_COLUMNS = ("arm", "variant", "statistic", "value", "null_mean", "null_sd", "z", "n", "MDE_pp", "verdict")


def tsv_rows(arm: str, rep: dict) -> list[list[str]]:
    rows = []
    f = lambda x: f"{x:.4f}"
    for vname in ("raw", "len_resid"):
        v = rep[vname]
        n = str(v["n"])
        for lv, r in v["median_radius"].items():
            rows.append([arm, vname, f"median_radius_{lv}", f(r), "NA", "NA", "NA", n, "NA", ""])
        for name, st in v["pairwise"].items():
            mde = f"{st['mde']['mde_delta_pair'] * 100:.2f}" if st["mde"].get("achievable") else "NA"
            rows.append([arm, vname, f"P[{name}]", f(st["frac_correct"]), f(st["null_mean"]), f(st["null_std"]),
                         f"{st['z']:.2f}", str(st["n"]), mde, st["verdict"]])
        s = v["spearman"]
        rows.append([arm, vname, "spearman_median", f(s["median"]), f(s["null_mean"]), f(s["null_std"]),
                     f"{s['z']:.2f}", n, "NA", s["verdict"]])
        rows.append([arm, vname, "spearman_q25", f(s["q25"]), "NA", "NA", "NA", n, "NA", ""])
        rows.append([arm, vname, "spearman_q75", f(s["q75"]), "NA", "NA", "NA", n, "NA", ""])
        rows.append([arm, vname, "spearman_IQR", f(s["iqr"]), "NA", "NA", "NA", n, "NA", ""])
        c = v["strict_chain"]
        mde = f"{c['mde']['mde'] * 100:.2f}" if c["mde"].get("achievable") else "NA"
        rows.append([arm, vname, "strict_chain_rate", f(c["rate"]), f(c["null_mean"]), f(c["null_std"]),
                     f"{c['z']:.2f}", n, mde, c["verdict"]])
    return rows
