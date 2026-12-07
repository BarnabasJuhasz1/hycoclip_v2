"""
Paper figures from saved outputs (CPU only; nothing is trained or evaluated here).

    python scripts/paper_figs.py [--only A1 A2 ...]

Each figure goes to output_validation/paper_figs/<name>.{pdf,png} at its print size (single column 3.35 in,
double column 7.0 in; every text >= 8 pt), its plotted numbers to output_validation/paper_figs_data/<name>.csv,
and a one-line description to paper_figs_data/manifest.json (read by the meeting report's figures index).
A figure whose inputs do not exist yet is skipped with a note; rerunning picks it up.

  A1  hierarchy probe (deep_hierarchy_probe.py hierchain -> paper_figs_data/hierchain_probe_paper.tsv):
      A1a order rate per chain link (parent closer to the origin than child), A1b median u per level
  A2  radius density, u = sqrt(c) d_geo(O, x): image / box image / caption / box text from cmp_ARM_n1000_<arm>.npz
      (n = 1000, d_geo field), H1-H4 from hierchain_<arm>.npz (every annotated box of shards 02049+02050)
  A3  per-sample cones (chain_cones_sample.py geometry on paper_figs_data/chain_sample_<key>.npz): true radius
      of every node and, per edge, the exterior angle vs the parent's aperture; also chain_cones_sample.py's own
      figure -> paper_figs_data/chain_cones_<key>.png
  A4  radial force w dT/du on box text per loss term (loss_forces.py JSONs), 5k..20k; > 0 = toward the origin
  A5  weighted term w T vs step (loss_forces.py JSONs), c12 and U1
  A6  ImageNet, retrieval mean and HyperLex g vs step of the 90k runs (read through the meeting report's get())

Colour = entity type in every figure: images orange (full darker), texts one blue ramp from caption / box text
(darkest) to H4 (lightest = most general), caption dash-dot. Arms (A1, A5, A6 only, never next to entity
colours): c12 violet, U1 green, U1_noscore yellow, hycoclip_vanila grey.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import math
import os
import re
import sys
import textwrap
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
OV = os.path.join(REPO, "output_validation")
FIG_DIR = os.path.join(OV, "paper_figs")
DATA_DIR = os.path.join(OV, "paper_figs_data")
REPORT_SCRIPTS = os.path.join(OV, "meeting_2026-11-04", "scripts")

COL1, COL2 = 3.35, 7.0          # single / double column width, inches
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
GOOD, BAD = "#0ca30c", "#d03b3b"

# entity -> (label, colour, linestyle, marker); texts: one validated blue ramp (box text -> H4, adjacent dL >= 0.09)
ENTITY = {
    "image": ("image", "#9a3a14", "-", "s"),
    "box_image": ("box image", "#eb6834", "-", "s"),
    "caption": ("caption", "#0d366b", "-.", "*"),
    "box_text": ("box text", "#104281", "-", "o"),
    "H1": ("H1", "#1c5cab", "-", "o"),
    "H2": ("H2", "#2a78d6", "-", "o"),
    "H3": ("H3", "#5598e7", "-", "o"),
    "H4": ("H4 (most general)", "#86b6ef", "-", "o"),
}
SHORT = {"image": "I", "box_image": "Ib", "caption": "T", "box_text": "Tb", "H1": "H1", "H2": "H2", "H3": "H3", "H4": "H4"}
# arm -> colour; these four pass all-pairs CVD dE >= 8 and normal dE >= 15 together (dataviz validator)
ARM_COLOUR = {"c12": "#6250d6", "U1": "#008300", "U1_noscore": "#eda100", "vanila": "#52514e", "vanila_light": MUTED}
STEP_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#104281"]   # 5k .. 20k, the box-text blue ramp (A4 is about box text)

MANIFEST: dict = {}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.titlesize": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.5, "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5})
    return plt


def save(fig, name: str, desc: str, rows: list[list] | None = None, header: list[str] | None = None,
         inputs: list[str] | None = None):
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    w, h = fig.get_size_inches()
    import matplotlib.pyplot as plt
    plt.close(fig)
    if rows is not None:
        with open(os.path.join(DATA_DIR, f"{name}.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(rows)
    MANIFEST[name] = {"desc": desc, "size_in": [round(w, 2), round(h, 2)], "inputs": sorted(inputs or []),
                      "data": f"{DATA_DIR}/{name}.csv" if rows is not None else None}
    print(f"-> {FIG_DIR}/{name}.pdf / .png ({w:.2f} x {h:.2f} in)")


def u_of(x: np.ndarray, curv: float) -> np.ndarray:
    """u = asinh(sqrt(c) |x_space|) = sqrt(c) d_geo(O, x), as losses.hier_radius (float64 here)."""
    return np.arcsinh(math.sqrt(curv) * np.linalg.norm(np.asarray(x, np.float64), axis=-1))


def npz(path):
    return np.load(path, allow_pickle=True) if os.path.exists(path) else None


# ============================================================================ A1 hierarchy probe

A1_TSV = os.path.join(DATA_DIR, "hierchain_probe_paper.tsv")
A1_GROUPS = [   # (figure label, probe labels, colour, marker filled)
    ("vanila_20k*", ["hycoclip_vanila_20k"], ARM_COLOUR["vanila_light"], False),
    ("vanila_90k", ["hycoclip_vanila_90k"], ARM_COLOUR["vanila"], True),
    ("c12", ["c12_20k"], ARM_COLOUR["c12"], True),
    ("U1 (seeds 0–2)", ["c12_hierchain_undetach_20k", "c12_hierchain_undetach_s1_20k", "c12_hierchain_undetach_s2_20k"],
     ARM_COLOUR["U1"], True),
    ("U1_noscore", ["c12_hierchain_undetach_noscore_20k"], ARM_COLOUR["U1_noscore"], True),
]
A1_TABLE_LABELS = {"hycoclip_vanila_20k": "vanila_20k*", "hycoclip_vanila_90k": "vanila_90k", "c12_20k": "c12",
                   "c12_hierchain_20k": "c12_hierchain", "c12_hierchain_undetach_20k": "U1 (seed 0)",
                   "c12_hierchain_undetach_s1_20k": "U1_s1", "c12_hierchain_undetach_s2_20k": "U1_s2",
                   "c12_hierchain_undetach_noscore_20k": "U1_noscore"}
LEVELS = ["box_text", "H1", "H2", "H3", "H4"]
LINKS = [("H1", "box_text"), ("H2", "H1"), ("H3", "H2"), ("H4", "H3")]      # (parent, child) = probe pair0..3


def a1_read():
    if not os.path.exists(A1_TSV):
        return None
    out = {}
    with open(A1_TSV) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.setdefault(r["arm"], {})[(r["statistic"], r["key"])] = float(r["value"])
    return out


def a1_table(T) -> tuple[list[str], list[list]]:
    header = (["model", "probe label", "n boxes"] + [f"median u {SHORT[l]}" for l in LEVELS] + ["median u T"]
              + [f"order {SHORT[p]}⊒{SHORT[c]}" for p, c in LINKS] + [f"valid {SHORT[p]}⊒{SHORT[c]}" for p, c in LINKS])
    rows = []
    for lab, name in A1_TABLE_LABELS.items():
        d = T.get(lab)
        if d is None:
            continue
        rows.append([name, lab, int(d[("n_ann", "all")])]
                    + [f"{d[('median_u', l)]:.4f}" for l in LEVELS + ["caption"]]
                    + [f"{d[('order_rate_u_parent_lt_u_child', f'pair{i}')]:.3f}" for i in range(4)]
                    + [f"{d[('valid_frac', f'pair{i}')]:.3f}" for i in range(4)])
    return header, rows


def fig_a1():
    plt = style()
    T = a1_read()
    if T is None:
        return f"no {A1_TSV} yet (_jobs/paper_probe_cones.sh)"
    groups = [g for g in A1_GROUPS if any(l in T for l in g[1])]
    header, rows = a1_table(T)

    # A1a: order rate per link
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    xs = np.arange(len(LINKS))
    dodge = np.linspace(-0.16, 0.16, len(groups))
    for (name, labs, col, filled), dx in zip(groups, dodge):
        have = [l for l in labs if l in T]
        v = np.array([[T[l][("order_rate_u_parent_lt_u_child", f"pair{i}")] for i in range(4)] for l in have])
        mean = v.mean(0)
        kw = dict(color=col, marker="o", ms=4.5, mfc=col if filled else SURFACE, mec=col, mew=1.2, lw=1.2)
        ax.plot(xs + dx, mean, label=name + ("" if len(have) == len(labs) else f" (n={len(have)})"), **kw)
        if len(have) > 1:
            ax.vlines(xs + dx, v.min(0), v.max(0), color=col, lw=1.2)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.text(len(LINKS) - 0.55, 0.5, "0.5", color=INK_2, va="bottom", ha="right")
    ax.set_xticks(xs, [f"{SHORT[p]}⊒{SHORT[c]}" for p, c in LINKS])
    ax.set_xlim(-0.45, len(LINKS) - 0.55)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("fraction with u(parent) < u(child)")
    ax.set_xlabel("chain link (parent ⊒ child)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=3, handlelength=1.6, columnspacing=0.9)
    save(fig, "A1a_hier_order_rate",
         "Hierarchy probe: per chain link, the fraction of valid pairs whose parent is closer to the origin than "
         "its child (u = √c·d_geo), all annotated HyperHi5 boxes of GRIT shards 02049+02050; U1: mean of seeds "
         "0–2 with min–max bar.", rows, header, [A1_TSV])

    # A1b: median u per level, one panel per model (own y-axis)
    fig, axes = plt.subplots(1, len(groups), figsize=(COL2, 1.95), squeeze=False)
    for ax, (name, labs, col, _) in zip(axes[0], groups):
        have = [l for l in labs if l in T]
        v = np.array([[T[l][("median_u", lv)] for lv in LEVELS] for l in have])
        mean = v.mean(0)
        ax.plot(range(len(LEVELS)), mean, color=AXIS, lw=1.0, zorder=1)
        for i, lv in enumerate(LEVELS):
            c = ENTITY[lv][1]
            if len(have) > 1:
                ax.vlines(i, v[:, i].min(), v[:, i].max(), color=c, lw=1.2, zorder=2)
            ax.plot(i, mean[i], "o", color=c, ms=5, mec=SURFACE, mew=0.8, zorder=3)
        ax.set_xticks(range(len(LEVELS)), [SHORT[l] for l in LEVELS])
        ax.set_xlim(-0.5, len(LEVELS) - 0.5)
        lo, hi = (v.min(), v.max())
        pad = max((hi - lo) * 0.15, 2e-4)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(name)
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("median u")
    fig.supxlabel("level (box text → H4 = most general)", y=0.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "A1b_hier_median_u",
         "Hierarchy probe: median u = √c·d_geo of box text and H1–H4 per model (own y-axis per panel; U1: mean of "
         "seeds 0–2 with min–max bar). Same records as A1a.", rows, header, [A1_TSV])


# ============================================================================ A2 radius density

A2_ARMS = [("vanila_90k", "hycoclip_vanila_90k"), ("c12", "c12_20k"), ("c12_hierchain", "c12_hierchain_20k"),
           ("U1 (seed 0)", "c12_hierchain_undetach_20k")]
CMP_ENT = {"image": "full_image", "box_image": "box_image", "caption": "full_text", "box_text": "box_text"}


def fig_a2():
    from scipy.stats import gaussian_kde
    plt = style()
    data, missing, inputs = [], [], []
    for title, lab in A2_ARMS:
        cp, hp = f"{OV}/cmp_ARM_n1000_{lab}.npz", f"{OV}/hierchain_{lab}.npz"
        c, h = npz(cp), npz(hp)
        if c is None or h is None:
            missing += [p for p, z in ((cp, c), (hp, h)) if z is None]
            continue
        inputs += [cp, hp]
        k = float(c["curv"])
        if abs(float(h["curv"]) - k) > 1e-9 or int(h["checkpoint_iteration"]) != int(c["checkpoint_iteration"]):
            raise RuntimeError(f"{lab}: cmp_ARM and hierchain npz are from different checkpoints")
        u = {e: math.sqrt(k) * np.asarray(c[f"{CMP_ENT[e]}/d_geo"], np.float64) for e in CMP_ENT}
        u.update({lv: u_of(h[f"{lv}/spatial"], k) for lv in ("H1", "H2", "H3", "H4")})
        floor = float(c["K_or_rho_min"]) if str(c["aperture_mode"]) == "domain" else None
        data.append((title, lab, u, floor))
    if not data:
        return f"missing {missing}"
    lo = min(v.min() for _, _, u, _ in data for v in u.values())
    hi = max(v.max() for _, _, u, _ in data for v in u.values())
    pad = 0.02 * (hi - lo)
    fig, axes = plt.subplots(1, len(data), figsize=(COL2, 2.05), sharex=True, squeeze=False)
    rows = []
    for ax, (title, lab, u, floor) in zip(axes[0], data):
        for e, (name, col, ls, _) in ENTITY.items():
            x = u[e]
            grid = np.linspace(x.min(), x.max(), 600)
            dens = gaussian_kde(x)(grid) if np.ptp(x) > 0 else np.zeros_like(grid)
            ax.plot(grid, dens, color=col, ls=ls, lw=1.3, label=name)
            q = np.percentile(x, [5, 50, 95])
            rows.append([title, lab, e, len(x), f"{q[0]:.4f}", f"{q[1]:.4f}", f"{q[2]:.4f}"])
        if floor is not None:
            ax.axvline(floor, color=INK_2, lw=0.9, ls=(0, (3, 2)), zorder=0)
            ax.text(floor, 0.98, f"ρ_min {floor:g} ", transform=ax.get_xaxis_transform(), color=INK_2,
                    ha="right", va="top")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0, 0].set_xlim(lo - pad, hi + pad)
    axes[0, 0].set_ylabel("density (own scale per panel)")
    fig.supxlabel("u = √c · d_geo(O, x)", y=0.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.17), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(w_pad=0.4)
    save(fig, "A2_radius_kde",
         "Radius density (Gaussian KDE, cut at the data range) of u = √c·d_geo per entity; image, box image, caption, "
         "box text: GRIT probe (shard 02050, n = 1000, cmp_ARM d_geo); H1–H4: every annotated HyperHi5 box of "
         "shards 02049+02050 (hierchain npz). Shared x-axis; dashed line = ρ_min of the domain aperture.",
         rows, ["panel", "label", "entity", "n", "u p5", "u median", "u p95"], inputs)
    if missing:
        print(f"[A2] panels without data: {missing}")


# ============================================================================ A3 per-sample cones

A3_KEYS = ["009981144", "009980679", "009988381.parent001"]
A3_ARMS = [("hycoclip_vanila_90k", "vanila_90k"), ("c12", "c12"), ("c12_hierchain_undetach", "U1")]


def fig_a3():
    import chain_cones_sample as CC
    from PIL import Image
    plt = style()
    done = []
    for key in A3_KEYS:
        path = os.path.join(DATA_DIR, f"chain_sample_{key}.npz")
        z = npz(path)
        if z is None:
            continue
        pids = [str(p) for p in z["pids"]]
        texts = json.loads(str(z["crop_texts"]))
        ents, edges = CC.entities(pids)
        arms = [(a, n) for a, n in A3_ARMS if a in [str(x) for x in z["arms"]]]
        geo = {a: CC.arm_geometry(z, a, ents, edges) for a, _ in arms}
        letter = {p: "ab"[i] if len(pids) > 1 else "" for i, p in enumerate(pids)}

        def lvl(ent):
            return ent.split("/")[-1].replace("full_image", "image")

        def node_label(ent):
            p, _, lv = ent.rpartition("/")
            word = {"caption": "caption", "image": "image", "box_image": "crop"}.get(lvl(ent)) or \
                textwrap.shorten(texts[p][lv], 16, placeholder="..")
            tag = (f"{letter[p]}:" if p and letter[p] else "") + SHORT[lvl(ent)]
            return f"{tag} {word}"

        def edge_label(a, d):
            p = a.rpartition("/")[0] or d.rpartition("/")[0]
            pre = f"{letter[p]}: " if p and letter[p] and "/" in a else ""
            return f"{pre}{SHORT[lvl(a)]}⊒{SHORT[lvl(d)]}"

        order = [f"{p}/{lv}" for p in pids for lv in ("H4", "H3", "H2", "H1", "box_text", "box_image")] + ["caption", "full_image"]
        n_nodes, n_edges = len(order), len(edges)
        h_head, h_lad, h_ang = 0.8, 0.15 * n_nodes + 0.35, 0.15 * n_edges + 0.4
        fig = plt.figure(figsize=(COL2, h_head + h_lad + h_ang))
        gs = fig.add_gridspec(3, len(arms), height_ratios=[h_head, h_lad, h_ang], hspace=0.58, wspace=0.12)

        # header: crops + full image, then the chain strings
        pics = [(f"crop {letter[p]}".strip(), Image.open(io.BytesIO(bytes(z[f"jpg/{p}/box_image"]))).convert("RGB"))
                for p in pids] + [("image", Image.open(io.BytesIO(bytes(z["jpg/full_image"]))).convert("RGB"))]
        hs = gs[0, :].subgridspec(1, len(pics) + 1, width_ratios=[0.55] * len(pics) + [7.0 - 0.55 * len(pics)], wspace=0.08)
        for i, (name, im) in enumerate(pics):
            ax = fig.add_subplot(hs[i])
            ax.imshow(im)
            ax.set_title(name, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(ENTITY["box_image" if name.startswith("crop") else "image"][1])
                sp.set_linewidth(1.5)
        ax = fig.add_subplot(hs[-1])
        ax.axis("off")
        lines = [f"{(letter[p] + ':  ') if letter[p] else ''}" + "  ⊒  ".join(
            f"{SHORT[lv]} {texts[p][lv]}" for lv in ("H4", "H3", "H2", "H1", "box_text")) for p in pids]
        lines.append("T  " + textwrap.shorten(str(z["caption"]), 95, placeholder=" ..."))
        ax.text(0.0, 1.0, f"sample {key}\n" + "\n".join(lines), va="top", ha="left", transform=ax.transAxes,
                color=INK, linespacing=1.35)

        rows = []
        ang_max = max(max(math.degrees(e["angle"]) for e in g["edges"].values()) for g in geo.values())
        ap_max = max(max(math.degrees(v) for v in g["psi"].values()) for g in geo.values())
        xmax = max(ang_max, ap_max) * 1.08
        for j, (arm, name) in enumerate(arms):
            g = geo[arm]
            kappa = float(z[f"{arm}/curv"])
            cfg = json.loads(str(z[f"{arm}/aperture_cfg"]))
            u = {k: 2 * math.atanh(r) for k, r in g["radius"].items()}      # |p| = tanh(u / 2)
            y = {k: i for i, k in enumerate(order)}
            n_in = sum(e["inside"] for e in g["edges"].values())

            # ladder: every node at its true u
            ax = fig.add_subplot(gs[1, j])
            for (a, d), e in g["edges"].items():
                ax.plot([u[a], u[d]], [y[a], y[d]], color=GOOD if e["inside"] else BAD, lw=1.0,
                        ls="-" if e["inside"] else (0, (2.5, 1.5)), zorder=2)
            for k in order:
                _, col, _, mk = ENTITY[lvl(k)]
                ax.plot(u[k], y[k], mk, color=col, ms=6 if mk == "*" else 4.5, mec=SURFACE, mew=0.6, zorder=3)
            if cfg.get("mode") == "domain":
                ax.axvline(cfg["rho_min"], color=INK_2, lw=0.8, ls=(0, (3, 2)), zorder=0)
            ax.set_ylim(n_nodes - 0.4, -0.6)
            ax.set_yticks(range(n_nodes), [node_label(k) for k in order] if j == 0 else [])
            ax.tick_params(axis="y", length=0)
            span = max(u.values()) - min(u.values())
            ax.set_xlim(min(u.values()) - 0.08 * span - 1e-4, max(u.values()) + 0.08 * span + 1e-4)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.ticklabel_format(axis="x", useOffset=False)
            ax.set_xlabel("u = √c·d_geo")
            ax.set_title(f"{name}: {n_in}/{n_edges} in cone")
            ax.grid(axis="x")

            # cone test per edge: exterior angle (dot) vs the parent's aperture (bar)
            ax = fig.add_subplot(gs[2, j])
            for i, ((a, d), e) in enumerate(g["edges"].items()):
                psi, ang = math.degrees(g["psi"][a]), math.degrees(e["angle"])
                ax.barh(i, psi, height=0.55, color=ENTITY[lvl(a)][1], alpha=0.35, lw=0)
                ax.plot(ang, i, "o" if e["inside"] else "x", color=GOOD if e["inside"] else BAD,
                        ms=4.5 if e["inside"] else 4.5, mew=1.3, zorder=3)
                rows.append([key, name, edge_label(a, d), f"{ang:.2f}", f"{psi:.2f}", "in" if e["inside"] else "out",
                             f"{u[a]:.5f}", f"{u[d]:.5f}", f"{kappa:g}"])
            ax.set_ylim(n_edges - 0.4, -0.6)
            ax.set_yticks(range(n_edges), [edge_label(a, d) for a, d in g["edges"]] if j == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(0, xmax)
            ax.set_xlabel("degrees")
            ax.grid(axis="x")
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig.legend([Line2D([], [], color=GOOD, lw=1.0), Line2D([], [], color=BAD, lw=1.0, ls=(0, (2.5, 1.5))),
                    Line2D([], [], ls="", marker="o", color=GOOD, ms=4.5),
                    Line2D([], [], ls="", marker="x", color=BAD, ms=4.5, mew=1.3), Patch(color=ENTITY["H2"][1], alpha=0.35, lw=0)],
                   ["child inside the parent's cone", "outside", "exterior angle (inside)", "exterior angle (outside)",
                    "parent's aperture"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, handlelength=1.6,
                   columnspacing=0.9)
        save(fig, f"A3_cones_{key}",
             f"Sample {key}: every node at its true u (edges green solid = child inside the parent's cone in 512-D, "
             f"red dashed = outside) and, per edge, the exterior angle vs the parent's aperture; arms "
             f"{', '.join(n for _, n in arms)} (geometry of scripts/chain_cones_sample.py).", rows,
             ["sample", "arm", "edge (parent⊒child)", "angle deg", "aperture deg", "inside", "u parent", "u child",
              "curvature"], [path])
        # chain_cones_sample.py's own figure (all edge slices), next to the data
        CC.cmd_plot(argparse.Namespace(key=key, npz=path, arms=None, style="rows", dpi=100,
                                       out_stem=os.path.join(DATA_DIR, f"chain_cones_{key}")))
        done.append(key)
    if not done:
        return f"no {DATA_DIR}/chain_sample_<key>.npz yet (_jobs/paper_probe_cones.sh)"


# ============================================================================ A4 / A5 loss forces

LF_DIR = os.path.join(OV, "loss_forces")
LF_STEPS = [5000, 10000, 15000, 20000]
PAIR_SHORT = {"text_image": "T⊒I", "box_text_image": "Tb⊒Ib", "cross_image": "Ib⊒I", "cross_text": "Tb⊒T"}


def term_label(t):
    kind, _, pair = t.partition(":")
    return f"{kind} {PAIR_SHORT[pair]}" if pair else t


def lf_load(arm):
    out = {}
    for st in LF_STEPS:
        p = os.path.join(LF_DIR, f"{arm}_{st}.json")
        if os.path.exists(p):
            with open(p) as f:
                out[st] = json.load(f)
    return out


def fig_a4():
    plt = style()
    arms = [(a, n) for a, n in (("c12", "c12"), ("c12_hierchain", "c12_hierchain"), ("c12_hierchain_undetach", "U1"),
                                ("c12_undetach", "c12_undetach")) if lf_load(a)]
    if not any(a == "c12_hierchain_undetach" for a, _ in arms):
        return "no loss_forces JSONs for c12_hierchain_undetach yet (_jobs/paper_forces.sh)"
    runs = {a: lf_load(a) for a, _ in arms}
    terms = []
    for a, _ in arms:
        for r in runs[a].values():
            for t in r["term_names"]:
                f = r["terms"][t]["force"]["box_text"]
                if f is not None and abs(f) > 0 and t not in terms:
                    terms.append(t)
    from loss_forces import TERM_ORDER
    terms = [t for t in TERM_ORDER if t in terms] + ["net"]
    fig, axes = plt.subplots(1, len(arms), figsize=(COL2, 0.24 * len(terms) + 0.9), sharex=True, sharey=True,
                             squeeze=False)
    rows, inputs, hbar = [], [], 0.8 / len(LF_STEPS)
    vmax = 0.0
    for ax, (arm, name) in zip(axes[0], arms):
        for k, st in enumerate(LF_STEPS):
            r = runs[arm].get(st)
            if r is None:
                continue
            inputs.append(os.path.join(LF_DIR, f"{arm}_{st}.json"))
            vals = []
            for t in terms[:-1]:
                d = r["terms"].get(t)
                vals.append(0.0 if d is None or d["force"]["box_text"] is None else d["force"]["box_text"])
            vals.append(sum(vals))
            yy = np.arange(len(terms)) - 0.4 + hbar * (k + 0.5)
            ax.barh(yy, vals, height=hbar * 0.85, color=STEP_RAMP[k], lw=0, label=f"{st // 1000}k")
            vmax = max(vmax, max(abs(v) for v in vals))
            rows += [[name, arm, st, t, f"{v:.6g}"] for t, v in zip(terms, vals)]
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.axhline(len(terms) - 1.5, color=AXIS, lw=0.6)
        ax.set_title(name)
        ax.grid(axis="x")
    ax0 = axes[0, 0]
    ax0.set_xscale("symlog", linthresh=1e-4, linscale=0.6)
    lim = 10 ** math.ceil(math.log10(vmax * 1.05))
    ax0.set_xlim(-lim, lim)
    major = [-1e-2, 0.0, 1e-2]
    minor = [s * 10.0 ** e for s in (-1, 1) for e in range(-4, int(round(math.log10(lim))) + 1) if 10.0 ** e != 1e-2]
    for ax in axes[0]:
        ax.set_xticks(major, ["0" if t == 0 else f"{'−' if t < 0 else ''}1e{int(round(math.log10(abs(t))))}" for t in major])
        ax.set_xticks(minor, minor=True)
    ax0.set_yticks(range(len(terms)), [term_label(t) if t != "net" else "net (sum)" for t in terms])
    ax0.set_ylim(len(terms) - 0.5, -0.5)
    ax0.tick_params(axis="y", length=0)
    fig.supxlabel("radial force on box text, mean w·∂T/∂u   (> 0: toward the origin; symlog, linear within ±1e−4)", y=0.0)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.07), title=None,
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, "A4_forces_box_text",
         "Radial force on box text per loss term, mean over instances of w·∂T/∂u (u = √c·d_geo; > 0 = gradient descent "
         f"moves box text toward the origin) at {', '.join(f'{s // 1000}k' for s in LF_STEPS)}; 8 fixed batches of 192 "
         f"(scripts/loss_forces.py); panels: {', '.join(n for _, n in arms)}.",
         rows, ["panel", "arm", "step", "term", "force_box_text"], inputs)


def fig_a5():
    plt = style()
    arms = [(a, n, ARM_COLOUR[n]) for a, n in (("c12", "c12"), ("c12_hierchain_undetach", "U1")) if lf_load(a)]
    if not any(n == "U1" for _, n, _ in arms):
        return "no loss_forces JSONs for c12_hierchain_undetach yet (_jobs/paper_forces.sh)"
    from loss_forces import TERM_ORDER
    runs = {a: lf_load(a) for a, _, _ in arms}
    terms = [t for t in TERM_ORDER if any(t in r["term_names"] for a, _, _ in arms for r in runs[a].values())] + ["total"]
    ncol = 4
    nrow = math.ceil(len(terms) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(COL2, 1.45 * nrow + 0.3), sharex=True, squeeze=False)
    rows, inputs = [], []
    for ax, t in zip(axes.flat, terms):
        w_seen = set()
        for arm, name, col in arms:
            pts = []
            for st, r in sorted(runs[arm].items()):
                inputs.append(os.path.join(LF_DIR, f"{arm}_{st}.json"))
                if t == "total":
                    v = sum(d["weight"] * d["value"] for d in r["terms"].values())
                elif t in r["term_names"]:
                    d = r["terms"][t]
                    v = d["weight"] * d["value"]
                    w_seen.add(f"{d['weight']:.3g}")
                else:
                    continue
                pts.append((st / 1000, v))
                rows.append([name, arm, st, t, f"{v:.6g}"])
            if pts:
                ax.plot(*zip(*pts), color=col, marker="o", ms=3.5, lw=1.3, label=name)
        w = f"  (w = {'/'.join(sorted(w_seen))})" if t.startswith(("L_pos", "L_chain", "L_rad", "L_floor")) and w_seen else ""
        ax.set_title(("total  Σ w·T" if t == "total" else term_label(t)) + w)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.grid(axis="y")
        ax.set_xticks([5, 10, 15, 20])
    for ax in list(axes.flat)[len(terms):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("step (k)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, "A5_terms_vs_step",
         "Weighted loss term w·T vs training step (checkpoints 5k–20k), mean over 8 fixed batches of 192 "
         "(scripts/loss_forces.py, contrastive / negative pools of 192, not training's 768); c12 vs U1. "
         "L_neg weight = λ_neg(t) at that step.", rows, ["arm label", "arm", "step", "term", "weighted"],
         sorted(set(inputs)))


# ============================================================================ A6 90k runs vs step

A6_RUNS = [("U1_90k", "U1_90k", ARM_COLOUR["U1"]), ("U1_noscore_90k", "U1_noscore_90k", ARM_COLOUR["U1_noscore"]),
           ("c12_90k (continued)", "c12_90k (cont.)", ARM_COLOUR["c12"]), ("vanila (90k run)", None, ARM_COLOUR["vanila"])]
# c12 at 90k is the continued run (fresh c12_full90k cancelled 2026-11-04); its 20k checkpoint is c12's (byte-identical)
A6_AT_20K = {"c12_90k (cont.)": "c12"}
A6_METRICS = [("ImageNet zero-shot (%)", "cls:imagenet"), ("retrieval mean R@k (%)", "ret:recall_mean"),
              ("HyperLex ρ (g)", "hl:g:all")]


def fig_a6():
    sys.path.insert(0, REPORT_SCRIPTS)
    import build_meeting_report as R
    plt = style()
    models = R.registry()
    R.add_discovered(models)
    K = {m.key: m for m in models}
    series, rows, inputs, counts = [], [], [], []
    for name, key, col in A6_RUNS:
        pts = {mt: [] for _, mt in A6_METRICS}
        for s in range(10000, 90001, 10000):
            if key is None:
                m = next((x for x in models if x.run == "hycoclip_vanila" and x.step == s), None)
            elif s == 20000 and key in A6_AT_20K:
                m = K[A6_AT_20K[key]]
            else:
                b = K[key]
                m = b if s == b.step else next((x for x in models if x.run == b.run and x.step == s), None)
                if m is None:
                    m = R.M(f"{key} @{s // 1000}k", b.run, s, b.group, key, "", "", run_dir=b.run_dir,
                            eval=f"{b.run}_{s // 1000}k", r2=f"{b.run}_{s // 1000}k", r1=None)
            if m is None:
                continue
            for _, mt in A6_METRICS:
                v, src, _ = R.get(m, mt)
                if isinstance(v, (int, float)):
                    pts[mt].append((s / 1000, v))
                    rows.append([name, m.key, s, mt, f"{v:.6g}", src])
                    inputs.append(src)
        n = len({x for p in pts.values() for x, _ in p})
        counts.append(f"{name}: {n}/9 steps")
        series.append((name, col, pts))
    if not rows:
        return "no evaluated step of any 90k run yet"
    fig, axes = plt.subplots(1, len(A6_METRICS), figsize=(COL2, 2.0), sharex=True, squeeze=False)
    for ax, (title, mt) in zip(axes[0], A6_METRICS):
        for name, col, pts in series:
            if pts[mt]:
                ax.plot(*zip(*pts[mt]), color=col, marker="o", ms=3.5, lw=1.3, label=name)
        ax.set_title(title)
        ax.set_xlabel("step (k)")
        ax.set_xticks(range(10, 91, 20))
        ax.set_xlim(5, 95)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.grid(axis="y")
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=0.8)
    save(fig, "A6_90k_vs_step",
         "90k runs, every evaluated 10k checkpoint: ImageNet zero-shot accuracy, retrieval mean R@k (8 COCO/Flickr "
         "numbers) and HyperLex ρ with the chain score g (same files and scoring as the report's Section 7). "
         f"Evaluated so far: {'; '.join(counts)}.", rows, ["run", "model key", "step", "metric", "value", "source"],
         sorted(set(inputs)))


FIGS = {"A1": fig_a1, "A2": fig_a2, "A3": fig_a3, "A4": fig_a4, "A5": fig_a5, "A6": fig_a6}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=sorted(FIGS), default=sorted(FIGS))
    _A = p.parse_args()
    os.chdir(REPO)
    mpath = os.path.join(DATA_DIR, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            MANIFEST.update(json.load(f))
    failed = []
    for name in _A.only:
        try:
            why = FIGS[name]()
            if why:
                print(f"[{name} skipped: {why}]")
        except Exception:   # noqa: BLE001 -- one broken figure must not stop the others (or the report build)
            traceback.print_exc()
            failed.append(name)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(mpath, "w") as f:
        json.dump(MANIFEST, f, indent=1, sort_keys=True)
    if failed:
        print(f"[FAILED: {failed}]")
        sys.exit(1)


if __name__ == "__main__":
    main()
