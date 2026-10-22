"""
HoroPCA (Chami et al., ICML 2021; official code, github.com/HazyResearch/HoroPCA)
2-D views of an arm's embeddings, in the style of the HyCoCLIP paper's HoroPCA
figure, plus the HyperHi5 hierarchy levels.

    python scripts/horopca_arms.py --arms c12 c12_hierchain c12_hierchain_floor
    python scripts/horopca_arms.py --arms ... --replot     # redraw from the saved .npz/.json, no refit

Inputs (already extracted, no GPU / model needed):
  output_validation/cmp_ARM_n1000_<arm>_<step>.npz   the 1000 grit_native_1k samples
      (same samples for every arm): full_image, box_image, full_text, box_text
  output_validation/hierchain_<arm>_<step>.npz       2010 HyperHi5 boxes: caption,
      box_text, H1..H4 (H1 = the level just above the box, H4 = most general, the
      training mapper's convention); a level H_k is kept only where it differs
      from its child (`valid[:, k-1]`), so repeated strings are not plotted twice.
      Older extractions have no caption; that level is then skipped.

Geometry: spatial components x~ on the curvature -kappa hyperboloid are mapped
to the UNIT Poincare ball (curvature -1, what HoroPCA assumes) by
    x' = sqrt(kappa) x~,  p = x' / (1 + sqrt(1 + |x'|^2))
i.e. the -kappa geometry rescaled to -1 (hycoclip.lorentz.lorentz_to_poincare
alone lands in the ball of radius 1/sqrt(kappa) instead). |p| = tanh(d/2) with
d = asinh(sqrt(kappa)|x~|) the geodesic distance to the origin.

No centering by default: the origin is the models' generality anchor, and
HoroPCA's submanifold passes through it. --center reflects the Frechet mean to
the origin first (HoroPCA's own preprocessing), which moves that anchor.

One HoroPCA fit per arm, on a fixed-seed subsample of --fit-per-group points
from EVERY group (4 GRIT types + hierarchy levels), so no group dominates the
components; every point is then projected with that fit. float64 throughout.

The 2-D disks are zoomed to the data, with circles of constant |p| about O, since
every arm sits in a thin shell far from the boundary. The cone panel is computed
in the full 512-D space (hycoclip's own oxy_angle and aperture, at the arm's
theta_eval), not from the projection: a 2-D view cannot show cone membership.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hycoclip import lorentz as L
from hycoclip.losses import aperture

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_AA = parser.add_argument
_AA("--arms", nargs="+", required=True)
_AA("--step", default="20k")
_AA("--npz-dir", default="output_validation")
_AA("--out-dir", default="output_validation")
_AA("--horopca-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "HoroPCA"),
    help="Clone of github.com/HazyResearch/HoroPCA.")
_AA("--fit-per-group", type=int, default=300, help="Points per group in the fit subsample.")
_AA("--lr", type=float, default=5e-2, help="HoroPCA Adam lr (as scripts/save_embeddings.py).")
_AA("--max-steps", type=int, default=500)
_AA("--center", action="store_true", help="Reflect the Frechet mean to the origin before fitting.")
_AA("--no-metrics", action="store_true", help="Skip HoroPCA's distortion metrics on the fit subsample.")
_AA("--replot", action="store_true", help="Redraw from a previous run's .npz/.json instead of refitting.")
_AA("--n-chains", type=int, default=40, help="Sample boxes drawn as H4 -> ... -> caption polylines.")
_AA("--seed", type=int, default=0)

# (group, npz key, label, color). GRIT colors follow the HyCoCLIP paper figure (matplotlib tab10).
GRIT_GROUPS = [("full_image", "Images", "#1f77b4"), ("box_image", "Image boxes", "#ff7f0e"),
               ("full_text", "Texts", "#2ca02c"), ("box_text", "Text boxes", "#d62728")]
# Ordinal blue ramp (steps 250..700), general (light) -> specific (dark).
HIER_GROUPS = [("H4", "H4 (most general)", "#86b6ef"), ("H3", "H3", "#5598e7"), ("H2", "H2", "#2a78d6"),
               ("H1", "H1", "#1c5cab"), ("box_text", "Box text", "#104281"), ("caption", "Caption", "#0d366b")]
CHAIN = ["box_text", "H1", "H2", "H3", "H4"]          # hier npz pair l: child CHAIN[l] -> parent CHAIN[l+1]
GRIT_PAIRS = [("full_text", "full_image"), ("box_text", "box_image"), ("box_text", "full_text"),
              ("box_image", "full_image")]
INK, INK_2, INK_3, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"


def _legacy_solve(B, A):
    """torch<1.9 `torch.solve(B, A) -> (X, LU)` with A X = B, removed in torch 2.x. HoroPCA
    (tested on torch 1.8.1) calls it in geom/minkowski.py; only X is used there."""
    return torch.linalg.solve(A, B), None


def _pairwise_distance(x, keepdim=False):
    """Drop-in for HoroPCA's geom.poincare.pairwise_distance, which broadcasts Mobius addition
    over an (N, N, D) tensor (~37 GB per intermediate at N=3000, D=512 in float64: OOM). Same
    unit-ball distance in closed form with O(N^2) memory:
        d(x, y) = arccosh(1 + 2|x - y|^2 / ((1 - |x|^2)(1 - |y|^2)))
    The diagonal is masked, so arccosh's infinite slope at 1 does not turn gradients into nan."""
    x2 = (x * x).sum(-1)
    sq = (x2[:, None] + x2[None, :] - 2.0 * x @ x.transpose(0, 1)).clamp_min(0.0)
    arg = 1.0 + 2.0 * sq / ((1.0 - x2).clamp_min(1e-15)[:, None] * (1.0 - x2).clamp_min(1e-15)[None, :])
    diag = torch.eye(len(x), dtype=torch.bool, device=x.device)
    d = torch.where(diag, torch.zeros_like(arg), torch.acosh(torch.where(diag, torch.full_like(arg, 2.0),
                                                                         arg.clamp_min(1.0 + 1e-12))))
    return d.unsqueeze(-1) if keepdim else d


def import_horopca(path: str):
    torch.solve = _legacy_solve                 # shim, so the clone stays unmodified
    sys.path.insert(0, os.path.abspath(path))   # HoroPCA's top-level geom / learning / utils packages
    import geom.poincare as poincare
    poincare.pairwise_distance = _pairwise_distance   # looked up at call time by learning.pca and utils.metrics
    from learning.frechet import Frechet
    from learning.pca import HoroPCA
    return poincare, Frechet, HoroPCA


def to_unit_ball(spatial: np.ndarray, kappa: float) -> np.ndarray:
    x = np.sqrt(kappa) * np.asarray(spatial, dtype=np.float64)
    return x / (1.0 + np.sqrt(1.0 + np.sum(x * x, axis=-1, keepdims=True)))


def load_npz(arm: str, step: str, npz_dir: str):
    grit = np.load(os.path.join(npz_dir, f"cmp_ARM_n1000_{arm}_{step}.npz"), allow_pickle=True)
    hier = np.load(os.path.join(npz_dir, f"hierchain_{arm}_{step}.npz"), allow_pickle=True)
    if abs(float(hier["curv"]) - float(grit["curv"])) > 1e-9:
        raise SystemExit(f"{arm}: curvature differs between the two npz files")
    return grit, hier


def load_groups(grit, hier) -> tuple[dict, float]:
    kappa = float(grit["curv"])
    groups = {}
    for key, label, color in GRIT_GROUPS:
        groups[f"grit/{key}"] = dict(label=label, color=color, p=to_unit_ball(grit[f"{key}/spatial"], kappa))
    valid = np.asarray(hier["valid"], dtype=bool)          # (N, 4): pair l = (H_l -> H_{l+1}), H_0 = box_text
    for key, label, color in HIER_GROUPS:
        if f"{key}/spatial" not in hier.files:
            print(f"  [skip] hier/{key}: not in this extraction")
            continue
        keep = valid[:, int(key[1]) - 1] if key.startswith("H") else np.ones(len(valid), dtype=bool)
        groups[f"hier/{key}"] = dict(label=label, color=color, keep=keep,
                                     p=to_unit_ball(hier[f"{key}/spatial"], kappa)[keep])
    return groups, kappa


def cone_violations(grit, hier, seed: int) -> list[dict]:
    """Directed-cone violation `oxy_angle(parent, child) > aperture(parent)` in the full space, for
    matched pairs and for one shuffled re-pairing (the null: what the cones give unrelated points)."""
    rng = np.random.default_rng(seed)
    curv = torch.tensor(float(hier["curv"]), dtype=torch.float64)
    cfg = OmegaConf.create(json.loads(str(hier["aperture_cfg"])))
    theta = float(hier["theta_eval"])
    valid = np.asarray(hier["valid"], dtype=bool)

    def one(name, parent, child):
        p, c = torch.from_numpy(np.asarray(parent, np.float64)), torch.from_numpy(np.asarray(child, np.float64))
        ap = aperture(p, curv, cfg, theta)
        null = L.oxy_angle(p, c[torch.from_numpy(rng.permutation(len(c)))], curv)
        ang = L.oxy_angle(p, c, curv)
        return dict(pair=name, n=len(c), viol=float((ang > ap).double().mean()),
                    viol_null=float((null > ap).double().mean()),
                    angle_deg=float(np.degrees(ang.mean())), aperture_deg=float(np.degrees(ap.mean())))

    rows = [one(f"{CHAIN[l + 1]} > {CHAIN[l]}", hier[f"{CHAIN[l + 1]}/spatial"][valid[:, l]],
                hier[f"{CHAIN[l]}/spatial"][valid[:, l]]) for l in reversed(range(4))]
    if "caption/spatial" in hier.files:
        rows.append(one("box_text > caption", hier["box_text/spatial"], hier["caption/spatial"]))
    rows += [one(f"GRIT {p} > {c}", grit[f"{p}/spatial"], grit[f"{c}/spatial"]) for p, c in GRIT_PAIRS]
    return rows


def fit_project(groups: dict, _A, poincare, Frechet, HoroPCA) -> tuple[dict, dict]:
    torch.manual_seed(_A.seed)
    rng = np.random.default_rng(_A.seed)
    fit = []
    for g in groups.values():
        idx = rng.permutation(len(g["p"]))[:_A.fit_per_group]
        fit.append(g["p"][idx])
    # Repeated strings (a shared H4 term, one caption over several boxes) give identical points:
    # drop them, else they overweight the fit and HoroPCA's distortion divides by a zero distance.
    x_fit = torch.from_numpy(np.unique(np.concatenate(fit), axis=0)).double()
    all_x = {k: torch.from_numpy(g["p"]).double() for k, g in groups.items()}

    if _A.center:
        mu = Frechet(lr=1e-2, eps=1e-5, max_steps=5000).mean(x_fit)
        x_fit = poincare.reflect_at_zero(x_fit, mu)
        all_x = {k: poincare.reflect_at_zero(v, mu) for k, v in all_x.items()}

    model = HoroPCA(dim=x_fit.shape[1], n_components=2, lr=_A.lr, max_steps=_A.max_steps).double()
    model.fit(x_fit, iterative=False, optim=True)
    with torch.no_grad():
        proj = {k: model.map_to_ball(v).numpy() for k, v in all_x.items()}
    metrics = {"n_fit": int(x_fit.shape[0])}
    if not _A.no_metrics:
        m = model.compute_metrics(x_fit)
        metrics.update({k: (float(v) if not isinstance(v, bool) else v) for k, v in m.items()})
    return proj, metrics


def _zoomed_disk(ax, xy_all: np.ndarray, title: str) -> None:
    """Square window on the bulk of the points (0.5-99.5th pct), widened to include O when O is
    close; circles of constant |p| about O so radial order reads directly; else an arrow to O."""
    lo, hi = np.percentile(xy_all, 0.5, axis=0), np.percentile(xy_all, 99.5, axis=0)
    c, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.15
    if np.linalg.norm(c) < 2.5 * half:          # O is near: frame it too
        lo, hi = np.minimum(lo, 0), np.maximum(hi, 0)
        c, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.12
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect("equal")

    corners = np.array([[c[0] + sx * half, c[1] + sy * half] for sx in (-1, 1) for sy in (-1, 1)])
    r_lo = 0.0 if np.all(np.abs(c) < half) else max(np.linalg.norm(c) - half * np.sqrt(2), 0)
    r_hi = np.linalg.norm(corners, axis=1).max()
    ticks = matplotlib.ticker.MaxNLocator(6).tick_values(r_lo, r_hi)
    u = c / max(np.linalg.norm(c), 1e-12)
    perp = np.array([-u[1], u[0]])
    for r in ticks:
        if r <= 0:
            continue
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=GRID, linewidth=0.9, zorder=0))
        # labels stacked along the ray from O through the window centre, nudged sideways off the data
        q = r * u + perp * half * 0.8
        if np.all(np.abs(q - c) < half * 0.97):
            ax.annotate(f"|p|={r:.3g}", q, fontsize=7.5, color=INK_3, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"), zorder=1)
    if np.all(np.abs(c) < half):
        ax.plot(0, 0, "o", color=INK, markersize=4, zorder=6)
        ax.annotate("O", (0, 0), xytext=(5, 4), textcoords="offset points", color=INK, fontsize=11, zorder=6)
    else:
        d = -u   # short arrow at the edge toward O; its explanation goes in a corner, off the data
        ax.annotate("", xy=c + d * half * 0.99, xytext=c + d * half * 0.84,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6), zorder=6)
        ax.text(0.99, 0.01, f"arrow at edge -> O, {np.linalg.norm(c):.3f} from window centre",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK_2,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9), zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_title(title, fontsize=11, color=INK)


def _median_path(ax, pts: list[np.ndarray], labels: list[str]) -> None:
    med = np.array([np.median(p, axis=0) for p in pts])
    ax.plot(med[:, 0], med[:, 1], color=INK, linewidth=2, zorder=7)
    ax.scatter(med[:, 0], med[:, 1], s=46, color=SURFACE, edgecolors=INK, linewidths=1.6, zorder=8)
    # consecutive medians closer than 4% of the window share one label ("H4 H3 H2"), so they never pile up
    tol = 0.04 * np.diff(ax.get_xlim())[0]
    runs = [[0]]
    for i in range(1, len(med)):
        (runs[-1].append(i) if np.linalg.norm(med[i] - med[runs[-1][-1]]) < tol else runs.append([i]))
    for run in runs:
        ax.annotate(" ".join(labels[i] for i in run), med[run].mean(0), xytext=(8, -4), textcoords="offset points",
                    fontsize=8.5, color=INK, zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none",
                                                                 alpha=0.85))


def plot_arm(arm: str, kappa: float, groups: dict, proj: dict, metrics: dict, cones: list[dict],
             center: bool, n_chains: int, seed: int, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 13.5))
    tag = "Frechet-centered" if center else "not centered"
    hier_keys = [k for k, _, _ in HIER_GROUPS if f"hier/{k}" in groups]

    # GRIT disk + medians of the four entity types
    ax = axes[0, 0]
    _zoomed_disk(ax, np.concatenate([proj[f"grit/{k}"] for k, _, _ in GRIT_GROUPS]),
                 "GRIT probe set (1000 samples), 2-D HoroPCA")
    for key, _, _ in GRIT_GROUPS:
        g, xy = groups[f"grit/{key}"], proj[f"grit/{key}"]
        ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.45, color=g["color"], label=g["label"], linewidths=0)
    med = {k: np.median(proj[f"grit/{k}"], axis=0) for k, _, _ in GRIT_GROUPS}
    for p, c in GRIT_PAIRS:   # parent -> child arrows between the medians
        ax.annotate("", xy=med[c], xytext=med[p], zorder=7,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.6, shrinkA=4, shrinkB=4))
    for k, lab, col in GRIT_GROUPS:
        ax.scatter(*med[k], s=60, color=col, edgecolors=SURFACE, linewidths=2, zorder=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=9, markerscale=2.5, frameon=False,
              title="arrows: parent -> child medians", title_fontsize=8.5)

    # Hierarchy disk: sample chains + median path general -> specific
    ax = axes[0, 1]
    n_hier = len(groups["hier/box_text"]["p"])
    _zoomed_disk(ax, np.concatenate([proj[f"hier/{k}"] for k in hier_keys]),
                 f"HyperHi5 hierarchy chain ({n_hier} boxes), 2-D HoroPCA")
    for key in reversed(hier_keys):   # specific first, general on top
        g, xy = groups[f"hier/{key}"], proj[f"hier/{key}"]
        ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.45, color=g["color"],
                   label=f"{g['label']} (n={len(xy)})", linewidths=0)
    full = np.all([groups[f"hier/{k}"]["keep"] for k in hier_keys], axis=0)
    rows = np.random.default_rng(seed).permutation(np.flatnonzero(full))[:n_chains]
    for i in rows:   # position of box i inside each (possibly filtered) level array
        line = np.array([proj[f"hier/{k}"][np.cumsum(groups[f"hier/{k}"]["keep"])[i] - 1] for k in hier_keys])
        ax.plot(line[:, 0], line[:, 1], color=INK_3, linewidth=0.6, alpha=0.5, zorder=2)
    _median_path(ax, [proj[f"hier/{k}"] for k in hier_keys], [k.replace("box_text", "box") for k in hier_keys])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5, markerscale=2.5,
              frameon=False, title=f"grey: {len(rows)} sample chains; black: median path", title_fontsize=8.5)

    # True radius in the full 512-D unit ball -- the 2-D projection does not preserve it.
    ax = axes[1, 0]
    order = [f"hier/{k}" for k in hier_keys] + [f"grit/{k}" for k, _, _ in GRIT_GROUPS]
    bp = ax.boxplot([np.linalg.norm(groups[k]["p"], axis=1) for k in order], vert=False, showfliers=False,
                    patch_artist=True, widths=0.6, medianprops=dict(color=INK, linewidth=1.5))
    for patch, k in zip(bp["boxes"], order):
        patch.set_facecolor(groups[k]["color"])
        patch.set_alpha(0.85)
        patch.set_edgecolor(INK_2)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([("hier: " if k.startswith("hier") else "GRIT: ") + groups[k]["label"] for k in order],
                       fontsize=9, color=INK_2)
    ax.axhline(len(hier_keys) + 0.5, color=INK_2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("Poincare norm |p| in the full 512-D unit ball  (= tanh(d/2))", color=INK_2)
    ax.set_title("True radius per group (before projection)", fontsize=11, color=INK)

    # Cone violations in 512-D vs the shuffled-pair null
    ax = axes[1, 1]
    y = np.arange(len(cones))[::-1]
    ax.barh(y, [r["viol"] for r in cones], height=0.6, color=INK_2, label="matched pairs")
    ax.scatter([r["viol_null"] for r in cones], y, marker="D", s=34, color=SURFACE, edgecolors=INK,
               linewidths=1.4, zorder=5, label="shuffled pairs (null)")
    for yi, r in zip(y, cones):
        ax.annotate(f"{100 * r['viol']:.0f}%  (angle {r['angle_deg']:.0f} vs aper {r['aperture_deg']:.0f} deg)",
                    (1.0, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2,
                    annotation_clip=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r["pair"] for r in cones], fontsize=9, color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of children OUTSIDE the parent's cone (512-D)", color=INK_2)
    ax.set_title("Entailment: cone violation, lower = entailed", fontsize=11, color=INK)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9)

    for ax in axes[1]:
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=9)

    dist = metrics.get("distortion")
    fig.suptitle(f"{arm}: HoroPCA to 2-D, unit Poincare ball (kappa={kappa:g} rescaled), {tag}"
                 + (f"   [avg distortion {dist:.3f}, unexplained var {metrics['unexplained_var']:.3f}"
                    f" on {metrics['n_fit']} fit points]" if dist is not None else ""),
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main(_A):
    if not _A.replot:
        poincare, Frechet, HoroPCA = import_horopca(_A.horopca_dir)
    suffix = "_centered" if _A.center else ""
    for arm in _A.arms:
        grit, hier = load_npz(arm, _A.step, _A.npz_dir)
        groups, kappa = load_groups(grit, hier)
        stem = os.path.join(_A.out_dir, f"horopca_{arm}_{_A.step}{suffix}")
        if _A.replot:
            saved = np.load(stem + ".npz")
            proj = {k: saved[f"{k}/xy"] for k in groups}
            with open(stem + ".json") as f:
                metrics = json.load(f)["metrics"]
        else:
            proj, metrics = fit_project(groups, _A, poincare, Frechet, HoroPCA)
        cones = cone_violations(grit, hier, _A.seed)
        plot_arm(arm, kappa, groups, proj, metrics, cones, _A.center, _A.n_chains, _A.seed, stem + ".png")

        summary = {"arm": arm, "step": _A.step, "kappa": kappa, "centered": _A.center, "metrics": metrics,
                   "cone_violations": cones, "groups": {}}
        print(f"[horopca] {arm}  kappa={kappa:g}  {'centered' if _A.center else 'not centered'}  "
              + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)))
        print(f"  {'group':<26}{'n':>6}{'|p| 512-D median':>18}{'|p| 2-D median':>16}")
        for k, g in groups.items():
            r_true = float(np.median(np.linalg.norm(g["p"], axis=1)))
            r_proj = float(np.median(np.linalg.norm(proj[k], axis=1)))
            summary["groups"][k] = {"label": g["label"], "n": len(g["p"]), "median_norm_true": r_true,
                                    "median_norm_proj": r_proj}
            print(f"  {k:<26}{len(g['p']):>6}{r_true:>18.4f}{r_proj:>16.4f}")
        print(f"  {'cone pair (parent > child)':<30}{'viol':>7}{'null':>7}")
        for r in cones:
            print(f"  {r['pair']:<30}{r['viol']:>7.3f}{r['viol_null']:>7.3f}")
        if not _A.replot:
            np.savez_compressed(stem + ".npz", **{f"{k}/xy": v for k, v in proj.items()})
        with open(stem + ".json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  -> {stem}.png / .json" + ("" if _A.replot else " / .npz"))


if __name__ == "__main__":
    main(parser.parse_args())
