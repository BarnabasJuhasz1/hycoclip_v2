"""
One GRIT image-caption pair with ALL of its crops and each crop's whole hierarchy,
drawn with exact geometry and the entailment cones.

Tree (parent > child), per crop b plus the shared caption / full image:
    b:H4 > b:H3 > b:H2 > b:H1 > b:box_text          (HyperHi5 chain of crop b)
    b:box_text > caption    b:box_text > b:box_image    b:box_image > full_image
    caption > full_image

    # 1) GPU node: encode every entity with every arm (texts are checked against
    #    output_validation/hierchain_<arm>_20k.npz)
    python scripts/chain_cones_sample.py extract --key 009983027 --arm c12 <ckpt> <cfg> ...
    # 2) anywhere: one figure per arm + one side-by-side overview of all arms
    python scripts/chain_cones_sample.py plot --key 009983027

--key IMG uses every crop of IMG that has a usable HyperHi5 chain; --key IMG.parentNNN
just that crop.

Why not HoroPCA for one sample: every arm puts its points in a narrow band around one
shared axis with radii that differ by only ~0.004-0.02, so HoroPCA's two directions of
largest spread are sideways ones; its 2-D radius has Spearman -0.12 (c12) / +0.10
(c12_hierchain) with the true radius. The views here keep what entailment depends on:

  * pair panels (exact): for parent a and child d, the linear plane span{a, d} of the
    Poincare ball is totally geodesic, so drawing it with a on the +x axis is an
    isometric copy of that hyperbolic plane: true radii, true exterior angle, and the
    cone's exact cross-section (the cone axis O->a lies in the plane). O is to the left
    in every panel, the cone opens to the right. Asserted against the 512-D angle.
  * overview (radius ladder): x = every node's TRUE 512-D |p| (exact), one schematic
    lane per crop, so "further left = closer to O = more general" reads directly for
    the whole tree; in/out on the edges is 512-D. (A 2-D plane through O cannot
    separate three chains and the images at once -- they overlap.)

Points are mapped to the unit Poincare ball by p = x'/(1 + sqrt(1 + |x'|^2)),
x' = sqrt(kappa) x~ (as scripts/horopca_arms.py); angles are curvature-invariant.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import textwrap

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hycoclip import lorentz as L
from hycoclip.data.webdataset_mapper import hier_chain_fields
from hycoclip.losses import aperture

HH5_DIR = "datasets/train/HyperHi5/v1/json_pairwise"   # as scripts/deep_hierarchy_probe.py
GRIT_DIR = "datasets/train/GRIT/tar_fitted"
SHARDS = ("02049", "02050")
CHAIN = ["H4", "H3", "H2", "H1", "box_text"]          # general -> specific, per crop
LEVEL_NAME = {"box_text": "box text", "box_image": "crop", "caption": "caption", "full_image": "full image"}
# crop identity: the categorical slots that pass all-pairs (blue, orange, aqua), then violet
CROP_HUES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK, INK_2, INK_3, GRID, SURFACE, GOOD, BAD = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff", "#0ca30c", "#d03b3b"


def default_npz(key: str) -> str:
    return os.path.join("output_validation", f"chain_sample_{key}.npz")


def _mix(hex_color: str, t: float) -> str:
    """Blend toward white by t (0 = the hue, 1 = white): lighter = more general."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float)
    return "#" + "".join(f"{int(round(v)):02x}" for v in c + (255 - c) * t)


def read_sample(key: str) -> dict:
    """Strings exactly as the hierchain probe encoded them (same json, tar, hier_chain_fields and
    'proposed' rule), plus the crops' and the full image's JPEG bytes from the GRIT tar."""
    img, _, only = key.partition(".")
    for shard in SHARDS:
        hh5 = json.load(open(os.path.join(HH5_DIR, f"{shard}.json")))
        if img not in hh5:
            continue
        with tarfile.open(os.path.join(GRIT_DIR, f"{shard}.tar")) as t:
            names = {m.name for m in t}
            read = lambda n: t.extractfile(t.getmember(n)).read()
            crops = []
            for pid in sorted(hh5[img]):
                if (only and pid != only) or f"{img}.{pid}.txt" not in names:
                    continue
                box = read(f"{img}.{pid}.txt").decode("utf-8")
                fields = hier_chain_fields(hh5[img][pid], box, use_proposed=True)   # chain="proposed" in the probe
                if fields is None:
                    continue
                h = fields[0]   # H1..H4
                crops.append(dict(pid=pid, texts=dict(zip(CHAIN, [h[3], h[2], h[1], h[0], box])),
                                  valid=fields[2], jpg=read(f"{img}.{pid}.jpg")))
            caption, full = read(f"{img}.child.txt").decode("utf-8"), read(f"{img}.child.jpg")
        if not crops:
            raise SystemExit(f"{key}: no crop with a usable HyperHi5 chain")
        return dict(img=img, crops=crops, caption=caption, full_jpg=full)
    raise SystemExit(f"{key}: not in HyperHi5 shards {SHARDS}")


def entities(pids: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    ents, edges = [], []
    for p in pids:
        ents += [f"{p}/{k}" for k in CHAIN] + [f"{p}/box_image"]
        edges += [(f"{p}/{a}", f"{p}/{b}") for a, b in zip(CHAIN, CHAIN[1:])]
        edges += [(f"{p}/box_text", "caption"), (f"{p}/box_text", f"{p}/box_image"), (f"{p}/box_image", "full_image")]
    return ents + ["caption", "full_image"], edges + [("caption", "full_image")]


# ----------------------------------------------------------------------------- extract (GPU)
def cmd_extract(_A):
    from PIL import Image
    import torchvision.transforms as T
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import extract_embeddings as EE
    from deep_hierarchy_probe import _load_arm
    from hycoclip import probe_sets as PS
    from hycoclip.tokenizer import Tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = read_sample(_A.key)
    pids = [c["pid"] for c in s["crops"]]
    text_ids = [f"{c['pid']}/{k}" for c in s["crops"] for k in CHAIN] + ["caption"]
    text_str = [c["texts"][k] for c in s["crops"] for k in CHAIN] + [s["caption"]]
    image_ids = [f"{p}/box_image" for p in pids] + ["full_image"]
    jpgs = [c["jpg"] for c in s["crops"]] + [s["full_jpg"]]
    # GroundedDatasetTarMapper's transform on wds.decode("pil") images
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor()])
    pix = torch.stack([tf(Image.open(io.BytesIO(b)).convert("RGB")) for b in jpgs])
    payload = {"key": _A.key, "img": s["img"], "pids": np.array(pids, dtype=object),
               "arms": np.array([a[0] for a in _A.arm], dtype=object), "caption": s["caption"],
               "crop_texts": json.dumps({c["pid"]: c["texts"] for c in s["crops"]}),
               **{f"jpg/{i}": np.frombuffer(b, dtype=np.uint8) for i, b in zip(image_ids, jpgs)}}
    tok = Tokenizer()
    for label, ckpt, cfg in _A.arm:
        model, _, it, theta = _load_arm(ckpt, cfg, device)
        with torch.no_grad():
            t = EE.encode_entity(model, tok, PS.ProbeSetBatch(keys=text_ids, texts=text_str), device, 32,
                                 project=True)["feats"].double().cpu().numpy()
            im = EE.encode_entity(model, tok, PS.ProbeSetBatch(keys=image_ids, images=pix), device, 32,
                                  project=True)["feats"].double().cpu().numpy()
        for k, v in zip(text_ids + image_ids, list(t) + list(im)):
            payload[f"{label}/{k}"] = v
        payload[f"{label}/curv"] = float(model.curv.exp().item())
        payload[f"{label}/theta"] = float(theta)
        payload[f"{label}/aperture_cfg"] = json.dumps(OmegaConf.to_container(model.entailment_cfg.aperture))
        payload[f"{label}/iteration"] = int(it)
        ref = os.path.join("output_validation", f"hierchain_{label}_{_A.step}.npz")   # same strings, same model?
        if os.path.exists(ref):
            h = np.load(ref, allow_pickle=True)
            keys = [str(k) for k in h["sample_key"]]
            diff = 0.0
            for p in pids:
                i = keys.index(f"{s['img']}.{p}")
                diff = max([diff] + [float(np.abs(h[f"{k}/spatial"][i] - payload[f"{label}/{p}/{k}"]).max())
                                     for k in CHAIN])
                if "caption/spatial" in h.files:
                    diff = max(diff, float(np.abs(h["caption/spatial"][i] - payload[f"{label}/caption"]).max()))
            print(f"[check] {label}: texts vs {ref}: max abs diff {diff:.2e}")
            assert diff < 1e-3, f"{label}: re-encoded texts differ from the hierchain npz"
        del model
    np.savez(_A.out or default_npz(_A.key), **payload)
    print(f"-> {_A.out or default_npz(_A.key)}")


# ----------------------------------------------------------------------------- geometry
def to_ball(x: np.ndarray, kappa: float) -> np.ndarray:
    x = np.sqrt(kappa) * np.asarray(x, np.float64)
    return x / (1.0 + np.sqrt(1.0 + np.sum(x * x, -1, keepdims=True)))


def mobius_add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x2, y2, xy = np.sum(x * x, -1, keepdims=True), np.sum(y * y, -1, keepdims=True), np.sum(x * y, -1, keepdims=True)
    return ((1 + 2 * xy + y2) * x + (1 - x2) * y) / (1 + 2 * xy + x2 * y2)


def geodesic(a: np.ndarray, b: np.ndarray, n: int = 60) -> np.ndarray:
    """Poincare geodesic segment a -> b: a (+) t ((-a) (+) b), t in [0, 1] rescaled in tanh space."""
    v = mobius_add(-a[None], b[None])[0]
    nv = np.linalg.norm(v)
    t = np.tanh(np.linspace(0, 1, n) * np.arctanh(nv))[:, None]
    return mobius_add(np.repeat(a[None], n, 0), t * v[None] / nv)


def cone_rays(apex: np.ndarray, psi: float, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The two geodesic rays bounding the cone of apex `apex` (2-D), at +-psi from outward radial."""
    u = apex / np.linalg.norm(apex)
    rot = lambda a: np.array([np.cos(a) * u[0] - np.sin(a) * u[1], np.sin(a) * u[0] + np.cos(a) * u[1]])
    s = (1 - np.geomspace(1, 1e-5, n))[:, None]
    return (mobius_add(np.repeat(apex[None], n, 0), s * rot(psi)[None]),
            mobius_add(np.repeat(apex[None], n, 0), s * rot(-psi)[None]))


def lift(p: np.ndarray) -> torch.Tensor:   # unit-ball point -> Lorentz space components, curvature 1
    p = torch.from_numpy(np.atleast_2d(np.asarray(p, np.float64)))
    return 2 * p / (1 - (p * p).sum(-1, keepdim=True))


def arm_geometry(z, arm: str, ents: list[str], edges: list[tuple[str, str]]) -> dict:
    kappa = float(z[f"{arm}/curv"])
    curv = torch.tensor(kappa, dtype=torch.float64)
    cfg = OmegaConf.create(json.loads(str(z[f"{arm}/aperture_cfg"])))
    x = {k: np.asarray(z[f"{arm}/{k}"], np.float64) for k in ents}
    p = {k: to_ball(v, kappa) for k, v in x.items()}
    psi = {k: float(aperture(torch.from_numpy(x[k])[None], curv, cfg, float(z[f"{arm}/theta"]))[0]) for k in ents}
    out = {}
    for a, d in edges:
        xa, xd = torch.from_numpy(x[a])[None], torch.from_numpy(x[d])[None]
        ang = float(L.oxy_angle(xa, xd, curv)[0])
        # exact slice: a on +x, d at its true radius and true angle at O
        ra, rd = np.linalg.norm(p[a]), np.linalg.norm(p[d])
        phi = np.arccos(np.clip(p[a] @ p[d] / (ra * rd), -1, 1))
        a2, d2 = np.array([ra, 0.0]), rd * np.array([np.cos(phi), np.sin(phi)])
        # exactness check without oxy_angle's eps=1e-6 (it shifts close pairs by ~1e-4 rad); the in/out
        # decision keeps the model's own eps, as training and the geometry report use it
        ang_exact = float(L.oxy_angle(xa, xd, curv, eps=1e-15)[0])
        ang2 = float(L.oxy_angle(lift(a2), lift(d2), torch.tensor(1.0, dtype=torch.float64), eps=1e-15)[0])
        assert abs(ang2 - ang_exact) < 1e-6, f"{arm} {a}>{d}: slice angle {ang2} != 512-D {ang_exact}"
        out[(a, d)] = dict(angle=ang, inside=ang < psi[a], a2=a2, d2=d2, dr=rd - ra, phi=phi)
    # disk overview: plane through O spanned by e1 = the mean direction (radial) and e2 = the direction
    # that best separates the crops (top principal direction of the per-crop centroids after removing
    # e1; the top residual direction for one crop), each point at its true |p|
    P = np.stack([p[k] for k in ents])
    e1 = P.mean(0) / np.linalg.norm(P.mean(0))
    R = P - np.outer(P @ e1, e1)
    crops = sorted({k.split("/")[0] for k in ents if "/" in k})
    if len(crops) > 1:
        C = np.stack([R[[i for i, k in enumerate(ents) if k.startswith(c + "/")]].mean(0) for c in crops])
        e2 = np.linalg.svd(C - C.mean(0), full_matrices=False)[2][0]
    else:
        e2 = np.linalg.svd(R, full_matrices=False)[2][0]
    e2 = e2 - (e2 @ e1) * e1
    B = np.stack([e1, e2 / np.linalg.norm(e2)], 1)
    q = P @ B
    plane = {k: np.linalg.norm(P[i]) * q[i] / np.linalg.norm(q[i]) for i, k in enumerate(ents)}
    share = dict(zip(ents, np.linalg.norm(q, axis=1) / np.linalg.norm(P, axis=1)))
    return dict(p=p, psi=psi, edges=out, plane=plane, share=share,
                radius={k: float(np.linalg.norm(v)) for k, v in p.items()})


# ----------------------------------------------------------------------------- styling
class Style:
    """Colour = which crop (categorical), lightness = level (lighter = more general); shared nodes in ink."""

    def __init__(self, pids: list[str], crop_texts: dict):
        self.pids, self.crop_texts = pids, crop_texts
        self.hue = {p: CROP_HUES[i % len(CROP_HUES)] for i, p in enumerate(pids)}

    def color(self, ent: str) -> str:
        if "/" not in ent:
            return INK_2 if ent == "caption" else INK
        pid, lvl = ent.split("/")
        t = {"H4": 0.62, "H3": 0.47, "H2": 0.32, "H1": 0.16, "box_text": 0.0, "box_image": 0.0}[lvl]
        return _mix(self.hue[pid], t)

    def marker(self, ent: str) -> str:
        return "s" if ent.endswith("image") else ("*" if ent == "caption" else "o")

    def word(self, ent: str) -> str:
        """Just the node's own words ('insect', 'Two ants', 'crop', 'caption'): the marker colour says which crop."""
        if "/" not in ent:
            return LEVEL_NAME[ent]
        pid, lvl = ent.split("/")
        return "crop" if lvl == "box_image" else textwrap.shorten(self.crop_texts[pid][lvl], 22, placeholder="..")

    def short(self, ent: str) -> str:
        """Level plus the crop's own words, e.g. 'H2 sports facility'."""
        if "/" not in ent:
            return LEVEL_NAME[ent]
        pid, lvl = ent.split("/")
        if lvl == "box_image":
            return f"crop [{textwrap.shorten(self.crop_texts[pid]['box_text'], 18, placeholder='..')}]"
        word = textwrap.shorten(self.crop_texts[pid][lvl], 22, placeholder="..")
        return word if lvl == "box_text" else f"{lvl} {word}"


# ----------------------------------------------------------------------------- plot
def cmd_plot(_A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    z = np.load(_A.npz or default_npz(_A.key), allow_pickle=True)
    key, pids = str(z["key"]), [str(p) for p in z["pids"]]
    arms = [str(a) for a in z["arms"]]
    if _A.arms:
        arms = [a for a in arms if a in _A.arms]
    st = Style(pids, json.loads(str(z["crop_texts"])))
    ents, edges = entities(pids)
    geo = {arm: arm_geometry(z, arm, ents, edges) for arm in arms}

    for arm, g in geo.items():
        n_in = sum(e["inside"] for e in g["edges"].values())
        print(f"== {arm}: {n_in}/{len(edges)} edges inside")
        for (a, d), e in g["edges"].items():
            print(f"   {st.short(a):>28} > {st.short(d):<28} {'IN ' if e['inside'] else 'out'} "
                  f"angle {np.degrees(e['angle']):5.1f} vs aperture {np.degrees(g['psi'][a]):4.1f}   "
                  f"d|p| {e['dr']:+.4f}   apart at O {np.degrees(e['phi']):5.2f} deg")

    for arm, g in geo.items():
        print(f"   {arm} disk in-plane share: min {min(g['share'].values()):.2f}")

    stem = _A.out_stem or os.path.join("output_validation", f"chain_cones_{key}")
    per_row = len(CHAIN) - 1 + 3   # 4 chain edges + box_text>caption, box_text>crop, crop>full image
    if _A.style == "rows":
        plot_rows(z, st, pids, arms, geo, ents, edges, key, per_row, f"{stem}.png", _A.dpi)
        return
    # --style ladder: one figure per arm (ladder overview + every edge), plus all arms' ladders side by side
    for arm in arms:
        g = geo[arm]
        n = len(pids)
        fig = plt.figure(figsize=(30, 4.4 + 3.4 * (n + 1)))
        outer = GridSpec(2, 1, figure=fig, height_ratios=[4.4, 3.4 * (n + 1)], hspace=0.12)
        header(fig, outer[0], z, st, pids, title=f"{arm}:  {key}")
        body = GridSpecFromSubplotSpec(n + 1, 3 + per_row, subplot_spec=outer[1],
                                       width_ratios=[1, 1, 1] + [1] * per_row, wspace=0.28, hspace=0.55)
        overview(fig.add_subplot(body[:, :3]), arm, g, st, ents)
        for r, pid in enumerate(pids):
            crop_edges = [e for e in edges if e[0].startswith(pid + "/")]
            for c, (a, d) in enumerate(crop_edges):
                pair_panel(fig.add_subplot(body[r, 3 + c]), g, st, a, d)
        pair_panel(fig.add_subplot(body[n, 3]), g, st, "caption", "full_image")
        ax = fig.add_subplot(body[n, 4:])
        ax.axis("off")
        ax.text(0, 0.5, "Each small panel is the exact hyperbolic plane through O, the parent and the child:\n"
                        "O to the left (arrow), the parent's cone opening to the right, true radii and true angle.\n"
                        "Title: exterior angle vs the parent's aperture (512-D);  d|p| = child radius - parent radius.",
                fontsize=11, color=INK_2, va="center", transform=ax.transAxes)
        out = f"{stem}_{arm}.png"
        fig.savefig(out, dpi=_A.dpi, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {out}")

    # all arms' overviews side by side
    fig = plt.figure(figsize=(9 * len(arms), 12))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[4.4, 7], hspace=0.12)
    header(fig, outer[0], z, st, pids, title=f"{key}: whole hierarchy of every crop, all arms")
    row = GridSpecFromSubplotSpec(1, len(arms), subplot_spec=outer[1], wspace=0.28)
    lo = min(min(geo[a]["radius"].values()) for a in arms)
    hi = max(max(geo[a]["radius"].values()) for a in arms)
    for i, arm in enumerate(arms):
        overview(fig.add_subplot(row[i]), arm, geo[arm], st, ents, xlim=(lo, hi))
    out = f"{stem}_arms.png"
    fig.savefig(out, dpi=_A.dpi, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def plot_rows(z, st: Style, pids, arms, geo, ents, edges, key, per_row, out, dpi) -> None:
    """One figure, one block per arm: the cone disk (true radii) + every edge as an exact panel,
    one row of panels per crop; caption > full image closes the first row."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    n = len(pids)
    cols = per_row + 1
    fig = plt.figure(figsize=(4.2 * 2 + 2.9 * cols, 4.4 + 3.6 * n * len(arms)))
    outer = GridSpec(len(arms) + 1, 1, figure=fig, height_ratios=[4.4] + [3.6 * n] * len(arms), hspace=0.16)
    header(fig, outer[0], z, st, pids, title=f"{key}: the whole hierarchy of every crop (general -> specific)")
    for row, arm in enumerate(arms):
        g = geo[arm]
        blk = GridSpecFromSubplotSpec(n, 2 + cols, subplot_spec=outer[row + 1], width_ratios=[1.45, 1.45] + [1] * cols,
                                      wspace=0.3, hspace=0.62)
        disk_overview(fig.add_subplot(blk[:, :2]), arm, g, st, ents)
        for r, pid in enumerate(pids):
            for c, (a, d) in enumerate(e for e in edges if e[0].startswith(pid + "/")):
                pair_panel(fig.add_subplot(blk[r, 2 + c]), g, st, a, d)
        pair_panel(fig.add_subplot(blk[0, 2 + per_row]), g, st, "caption", "full_image")
    fig.savefig(out, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def disk_overview(ax, arm: str, g: dict, st: Style, ents: list[str]) -> None:
    """Every node at its TRUE |p| from O (direction: the plane of the top-2 singular vectors), each
    parent's cone with its true aperture, edges green/red by the 512-D test."""
    from horopca_arms import _zoomed_disk
    ov = g["plane"]
    pts = np.stack([ov[k] for k in ents])
    # zoom on the nodes (radii are exact, so this is safe): circles of constant |p| about O, an arrow at
    # the edge toward O; a little room past the nodes so the cones are seen opening
    c0 = pts.mean(0)
    _zoomed_disk(ax, np.vstack([pts, c0 + 1.25 * (pts - c0), 1.04 * pts]), "")
    half = np.diff(ax.get_xlim())[0] / 2
    for k in {a for a, _ in g["edges"]}:   # every parent's cone: true aperture, axis = outward radial
        for ray in cone_rays(ov[k], g["psi"][k]):
            ax.plot(ray[:, 0], ray[:, 1], color=st.color(k), linewidth=0.9, alpha=0.5, zorder=2)
    for (a, d), e in g["edges"].items():
        seg = geodesic(ov[a], ov[d])
        ax.plot(seg[:, 0], seg[:, 1], color=GOOD if e["inside"] else BAD, linewidth=2.0,
                linestyle="-" if e["inside"] else (0, (3, 2)), zorder=4)
    for k in ents:
        ax.scatter(*ov[k], s=110 if st.marker(k) != "o" else 60, marker=st.marker(k), color=st.color(k),
                   edgecolors=INK if k in ("caption", "full_image") else SURFACE, linewidths=1.3, zorder=6)
    # one label per group of near-coincident points, so none is hidden
    tol, groups = 0.04 * half, []
    for k in ents:
        grp = next((gr for gr in groups if np.linalg.norm(ov[gr[0]] - ov[k]) < tol), None)
        (grp.append(k) if grp is not None else groups.append([k]))
    for grp in groups:
        crops_in = {k.split("/")[0] for k in grp if "/" in k}
        if len(grp) > 4 and len(crops_in) > 1 and all(k.split("/")[-1].startswith("H") for k in grp):
            text = f"H levels of {len(crops_in)} crops ({len(grp)} nodes)"   # chains collapsed onto one spot
        else:
            text = ", ".join(st.word(k) for k in grp)
        ax.annotate(text, np.mean([ov[k] for k in grp], 0), xytext=(7, 4),
                    textcoords="offset points", fontsize=8.5, color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.85))
    n_in = sum(e["inside"] for e in g["edges"].values())
    ax.set_title(f"{arm}: whole hierarchy, true radius from O   [{n_in}/{len(g['edges'])} edges in]\n"
                 "green = child inside parent's cone (512-D), red dashed = outside", fontsize=11, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)


def header(fig, spec, z, st: Style, pids: list[str], title: str) -> None:
    """Crops + full image, then one line per crop with its chain, then the caption."""
    from PIL import Image
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    pics = [Image.open(io.BytesIO(bytes(z[f"jpg/{p}/box_image"]))).convert("RGB") for p in pids]
    pics.append(Image.open(io.BytesIO(bytes(z["jpg/full_image"]))).convert("RGB"))
    asp = [im.width / im.height for im in pics]
    hs = GridSpecFromSubplotSpec(1, len(pics) + 1, subplot_spec=spec, width_ratios=asp + [max(4.5, sum(asp) * 1.1)],
                                 wspace=0.05)
    for i, im in enumerate(pics):
        ax = fig.add_subplot(hs[i])
        ax.imshow(im)
        name = st.short(f"{pids[i]}/box_image") if i < len(pids) else "full image"
        col = st.hue[pids[i]] if i < len(pids) else INK
        ax.set_title(name, fontsize=10.5, color=INK, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(col)
            sp.set_linewidth(4)
    ax = fig.add_subplot(hs[-1])
    ax.axis("off")
    ax.set_title(title, fontsize=13, color=INK, loc="left")
    y = 0.9
    for p in pids:
        t = st.crop_texts[p]
        ax.scatter([0.005], [y - 0.03], s=110, color=st.hue[p], transform=ax.transAxes, clip_on=False)
        ax.text(0.025, y, f"{t['box_text']!r}", fontsize=11.5, color=INK, fontweight="bold", transform=ax.transAxes,
                va="top")
        ax.text(0.025, y - 0.11, "  <  ".join(f"{t[k]}" for k in ["H1", "H2", "H3", "H4"]) + "     (H1 ... H4)",
                fontsize=10.5, color=INK_2, transform=ax.transAxes, va="top")
        y -= 0.26
    ax.text(0.025, y, "caption: " + textwrap.shorten(str(z["caption"]), 120), fontsize=11, color=INK,
            transform=ax.transAxes, va="top", style="italic")


LADDER_STEP = {"H4": -0.36, "H3": -0.24, "H2": -0.12, "H1": 0.0, "box_text": 0.12, "box_image": 0.3,
               "caption": -0.12, "full_image": 0.12}


def ladder_y(ent: str, pids: list[str]) -> float:
    """One lane per crop (top to bottom), the shared caption / full image in the last lane; each level
    on its own step inside the lane, so equal radii (c12) never stack on one spot."""
    if "/" not in ent:
        return len(pids) + LADDER_STEP[ent]
    pid, lvl = ent.split("/")
    return pids.index(pid) + LADDER_STEP[lvl]


def overview(ax, arm: str, g: dict, st: Style, ents: list[str], xlim: tuple[float, float] | None = None) -> None:
    """Radius ladder: x = the TRUE 512-D |p| of every node (exact), y = schematic lane per crop."""
    pids = st.pids
    pos = {k: np.array([g["radius"][k], ladder_y(k, pids)]) for k in ents}
    for i in range(len(pids) + 1):
        ax.axhspan(i - 0.45, i + 0.45, color="#f4f3f0" if i % 2 == 0 else SURFACE, zorder=0, linewidth=0)
    for (a, d), e in g["edges"].items():
        ax.plot(*np.stack([pos[a], pos[d]]).T, color=GOOD if e["inside"] else BAD, linewidth=1.8,
                linestyle="-" if e["inside"] else (0, (3, 2)), zorder=3, alpha=0.9)
    for k in ents:
        ax.scatter(*pos[k], s=130 if st.marker(k) != "o" else 70, marker=st.marker(k), color=st.color(k),
                   edgecolors=INK if k in ("caption", "full_image") else SURFACE, linewidths=1.2, zorder=5)
        ax.annotate(st.short(k), pos[k], xytext=(7, 0), textcoords="offset points", fontsize=8.5, color=INK,
                    va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc=SURFACE, ec="none", alpha=0.75))
    lo, hi = xlim or (min(g["radius"].values()), max(g["radius"].values()))
    pad = (hi - lo) * 0.06
    ax.set_xlim(lo - pad, hi + (hi - lo) * 0.42)          # room on the right for the labels
    ax.set_ylim(len(pids) + 0.55, -0.55)
    ax.set_yticks(range(len(pids) + 1))
    ax.set_yticklabels([textwrap.shorten(st.crop_texts[p]["box_text"], 22, placeholder="..") for p in pids]
                       + ["caption / image"], fontsize=9.5, color=INK_2)
    ax.set_xlabel("true Poincare norm |p| (512-D)      <- toward O = more general", color=INK_2, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK_2, labelsize=9)
    n_in = sum(e["inside"] for e in g["edges"].values())
    ax.set_title(f"{arm}: every node at its true radius ({n_in}/{len(g['edges'])} edges inside the cone)\n"
                 "green = child inside parent's cone (512-D), red dashed = outside; lanes are schematic",
                 fontsize=11, color=INK)


def pair_panel(ax, g: dict, st: Style, a: str, d: str) -> None:
    """Exact slice span{a, d}: O to the left, a on the axis, the cone opening to the right."""
    e, psi = g["edges"][(a, d)], g["psi"][a]
    a2, d2 = e["a2"], e["d2"]
    half = max(np.linalg.norm(d2 - a2) * 1.35, 1e-4)
    c = (a2 + d2) / 2
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect("equal")
    r1, r2 = cone_rays(a2, psi)
    big = np.array([[a2[0] + 10, a2[1] + 10 * np.tan(psi)], [a2[0] + 10, a2[1] - 10 * np.tan(psi)]])
    # at this zoom the rays are straight to ~1e-6; fill the wedge between them out of the window
    ax.fill([a2[0], *r1[::5, 0], big[0, 0], big[1, 0], *r2[::-5, 0]],
            [a2[1], *r1[::5, 1], big[0, 1], big[1, 1], *r2[::-5, 1]], color=st.color(a), alpha=0.13, linewidth=0)
    for r in (r1, r2):
        ax.plot(r[:, 0], r[:, 1], color=st.color(a), linewidth=1.4)
    ax.axhline(0, color=INK_3, linewidth=0.8, linestyle=":", zorder=1)   # the cone axis: ray O -> a, extended
    seg = geodesic(a2, d2)
    ax.plot(seg[:, 0], seg[:, 1], color=GOOD if e["inside"] else BAD, linewidth=1.8,
            linestyle="-" if e["inside"] else (0, (3, 2)), zorder=3)
    for k, p in ((a, a2), (d, d2)):
        ax.scatter(*p, s=80 if st.marker(k) != "o" else 50, marker=st.marker(k), color=st.color(k),
                   edgecolors=SURFACE, linewidths=1.4, zorder=5)
    ax.annotate("", xy=(c[0] - half * 0.98, 0), xytext=(c[0] - half * 0.72, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4), zorder=6)
    ax.text(c[0] - half * 0.96, -half * 0.06, "to O", fontsize=7.5, color=INK_2, va="top")
    ax.set_title(f"{st.short(a)} >\n{st.short(d)}:  {'IN' if e['inside'] else 'OUT'}\n"
                 f"{np.degrees(e['angle']):.0f} vs {np.degrees(psi):.0f} deg,  d|p| {e['dr']:+.3f}",
                 fontsize=8.5, color=GOOD if e["inside"] else BAD)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="Encode every entity of the sample with each arm (GPU).")
    e.add_argument("--key", required=True, help="IMG (all crops with a chain) or IMG.parentNNN (one crop).")
    e.add_argument("--arm", nargs=3, action="append", required=True, metavar=("LABEL", "CKPT", "CFG"))
    e.add_argument("--step", default="20k", help="Suffix of the hierchain npz used for the text check.")
    e.add_argument("--out", default=None)
    d = sub.add_parser("plot", help="Draw the figures from the extract npz.")
    d.add_argument("--key", required=True)
    d.add_argument("--npz", default=None)
    d.add_argument("--arms", nargs="+", default=None, help="Subset/order of the extracted arms.")
    d.add_argument("--style", choices=("rows", "ladder"), default="rows",
                   help="rows: one figure, a block per arm (cone disk + edge panels); ladder: per-arm figures "
                        "with a radius ladder, better past 2 crops.")
    d.add_argument("--out-stem", default=None, help="Default: output_validation/chain_cones_<key>")
    d.add_argument("--dpi", type=int, default=100)
    _A = p.parse_args()
    {"extract": cmd_extract, "plot": cmd_plot}[_A.cmd](_A)


if __name__ == "__main__":
    main()
