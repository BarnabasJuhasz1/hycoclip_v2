"""
Scoring rules shared by every zero-shot evaluation path: the evaluators behind
scripts/evaluate.py (classification.py, hierarchical_metrics.py, retrieval.py) and
scripts/eval_zeroshot_modes.py / eval_retrieval_modes.py. One implementation, so the
two paths give identical numbers on the same embeddings.

Embedding space of a model (`embedding_space`):
  hyperbolic -- any MERU subclass of hycoclip.models or hycoclip.models2 (MERU, HyCoCLIP,
      HyCoCLIPHierChain, ...). encode_*(project=True) returns the space component x~ of a
      point on the hyperboloid of curvature -kappa (time component sqrt(1/kappa + |x~|^2)
      is implicit).
  euclidean  -- a CLIPBaseline of either module that is not a MERU. encode_*(project=True)
      returns L2-normalised vectors.
Any other class raises TypeError. Until 2026-10-22 the evaluators tested isinstance against
hycoclip.models only, so every hycoclip.models2 model silently took the Euclidean branch
(angle-only classification, raw-dot retrieval).

Scores S[q, c], higher = better, float64 on CPU. lorentz.py's
@torch.autocast(device_type="cuda", dtype=float32) decorators would downcast float64 on GPU
but leave CPU ops alone.
  dist   (hyperbolic) : -d_L(q, c) via lorentz.pairwise_dist(eps=1e-7); same ranking as the
                        Lorentz inner product of the original HyCoCLIP/MERU evaluator
  ang    (both)       : cosine of the (space) components, radius ignored. For a Euclidean
                        model this is its native score (explicit cosine).
  radial (hyperbolic) : -|u(q) - u(c)|, u(x) = asinh(sqrt(kappa) |x~|), angle ignored (diagnostic)
  dot    (hyperbolic) : q~ . c~, the pre-fix fallback score (diagnostic; reproduces old numbers)
Rankings use a stable descending sort (ties -> lower candidate index); predictions use
argmax (ties -> lowest class index).
"""
from __future__ import annotations

import numpy as np
import torch
from loguru import logger
from torch.nn import functional as F

import hycoclip.models as M1
import hycoclip.models2 as M2
from hycoclip import losses
from hycoclip import lorentz as L

MODES = {"hyperbolic": ("dist", "ang", "radial", "dot"), "euclidean": ("ang",)}
DEFAULT_MODES = {"hyperbolic": ("dist",), "euclidean": ("ang",)}

# Chunk sizes of the score matrices. Part of the protocol: both evaluation paths use these,
# so float64 matmul blocking (and therefore exact ties) is the same in both.
CLS_CHUNK = 4096
RET_CHUNK = 1024


def embedding_space(model) -> str:
    """'hyperbolic' or 'euclidean'; TypeError for any class this module does not know."""
    if isinstance(model, (M1.MERU, M2.MERU)):
        return "hyperbolic"
    if isinstance(model, (M1.CLIPBaseline, M2.CLIPBaseline)):
        return "euclidean"
    raise TypeError(
        f"Unrecognised model class {type(model).__module__}.{type(model).__name__}: zero-shot "
        "evaluation supports CLIPBaseline / MERU subclasses of hycoclip.models or hycoclip.models2. "
        "Add the class to hycoclip/evaluation/scoring.py:embedding_space instead of letting it fall "
        "back to another branch."
    )


def resolve_modes(space: str, modes) -> list[str]:
    """`modes` (None -> the space's default) validated against what the space supports."""
    modes = list(DEFAULT_MODES[space] if modes is None else modes)
    bad = [m for m in modes if m not in MODES[space]]
    if bad:
        raise ValueError(f"modes {bad} are not defined for a {space} model; choose from {MODES[space]}")
    return modes


def curvature(model) -> float | None:
    """kappa = model.curv.exp() of a hyperbolic model (read from the loaded weights), else None."""
    return float(model.curv.exp().item()) if embedding_space(model) == "hyperbolic" else None


def u_of(x: torch.Tensor, kappa: float) -> torch.Tensor:
    return torch.asinh(np.sqrt(kappa) * x.norm(dim=-1))


def score_fn(mode: str, kappa: float | None = None):
    """f(q, c) -> S of shape (len(q), len(c)), float64, higher = better."""
    if mode == "dist":
        kappa_t = torch.tensor(kappa, dtype=torch.float64)
        return lambda q, c: -L.pairwise_dist(q, c, kappa_t, eps=1e-7)
    if mode == "ang":
        def _ang(q, c):
            qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cn = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return qn @ cn.T
        return _ang
    if mode == "radial":
        return lambda q, c: -(u_of(q, kappa)[:, None] - u_of(c, kappa)[None, :]).abs()
    if mode == "dot":
        return lambda q, c: q @ c.T
    raise ValueError(f"unknown mode {mode!r}")


def log_unit_norm(feats: torch.Tensor, what: str) -> float:
    """Log how far Euclidean embeddings are from unit norm (the ang score normalises anyway)."""
    dev = float((feats.norm(dim=-1) - 1).abs().max())
    logger.info(f"{what}: max | ||x|| - 1 | = {dev:.2e} "
                f"({'L2-normalised' if dev < 1e-4 else 'NOT L2-normalised'} before scoring; ang = explicit cosine)")
    return dev


def _enforce_domain(model, feats: torch.Tensor) -> torch.Tensor:
    cfg = getattr(model, "entailment_cfg", None)
    if cfg is None or "aperture" not in cfg:
        return feats
    return losses.enforce_domain(feats[None], model.curv.exp(), cfg.aperture)[0]


@torch.inference_mode()
def class_embeddings(model, tokenizer, class_names, prompts, ensemble: str | None = None) -> torch.Tensor:
    """
    Prompt-averaged class embeddings, (num_classes, D) float64 on CPU.

    ensemble="tangent" (default for hyperbolic models): mean of encode_text(project=False) over
        prompts (tangent space, not normalised) -> * textual_alpha.exp() -> losses.enforce_domain
        (exactly where models2.encode_text applies it; no-op unless aperture mode is "domain")
        -> exp_map0. Class embeddings then live on the same manifold as the image embeddings.
    ensemble="euclidean" (default for Euclidean models): normalise -> average -> normalise.
        On a hyperbolic model this is the pre-fix fallback, kept for --check reproductions.
    """
    if ensemble is None:
        ensemble = "tangent" if embedding_space(model) == "hyperbolic" else "euclidean"
    all_class_feats = []
    for name in class_names:
        class_prompt_tokens = tokenizer([_pt.format(name) for _pt in prompts])
        class_feats = model.encode_text(class_prompt_tokens, project=False)
        if ensemble == "tangent":
            class_feats = class_feats.mean(dim=0)
            class_feats = class_feats * model.textual_alpha.exp()
            class_feats = _enforce_domain(model, class_feats)
            class_feats = L.exp_map0(class_feats, model.curv.exp())
        elif ensemble == "euclidean":
            class_feats = F.normalize(class_feats, dim=-1)
            class_feats = class_feats.mean(dim=0)
            class_feats = F.normalize(class_feats, dim=-1)
        else:
            raise ValueError(f"unknown ensemble {ensemble!r}")
        all_class_feats.append(class_feats)
    return torch.stack(all_class_feats, dim=0).double().cpu()


def predict(image_feats: torch.Tensor, classifier: torch.Tensor, score, chunk: int = CLS_CHUNK) -> torch.Tensor:
    # torch.argmax returns the FIRST maximal index -> ties broken by class index.
    return torch.cat([score(_x, classifier).argmax(dim=-1) for _x in image_feats.split(chunk)])


def rank(query_ids, query_feats, cand_ids, cand_feats, score, keep: int, chunk: int = RET_CHUNK) -> dict[int, list[int]]:
    """{query_id: [top-`keep` candidate ids, best first]}. The full row is stable-sorted, then
    truncated: recall@K only reads the first K entries."""
    out = {}
    for _ids, _q in zip(query_ids.split(chunk), query_feats.split(chunk)):
        S = score(_q, cand_feats)
        order = torch.sort(S, dim=1, descending=True, stable=True).indices[:, :keep]
        for _id, _c in zip(_ids, cand_ids[order]):
            out[_id.item()] = _c.tolist()
    return out
