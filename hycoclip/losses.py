import math
import random

import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig
from hycoclip import lorentz as L

_device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
_cast_dtype = torch.float32
_enable_autocast = torch.cuda.is_available() and _device_type == 'cuda'

# Pure infrastructure constants inherited unchanged from the pre-refactor
# hycoclip_loss (the per-pair aperture-threshold multipliers, and
# half_aperture's own epsilon) -- never part of the entailment ablation
# design (never vary across arms, never something an experimenter chooses),
# so they live here as code rather than as DictConfig fields an arm config
# could omit and silently get defaulted for the wrong aperture mode. Only
# read by aperture()'s/entailment_loss()'s meru branches.
MERU_GLOBAL_THRESH = 0.7   # inter-modal pairs: text<->image, box_text<->box_image
MERU_LOCAL_THRESH = 1.2    # intra-modal pairs: box_image<->image, box_text<->text
MERU_HALF_APERTURE_EPS = 1e-6  # matches L.half_aperture's own default eps
MERU_THRESH_BY_KIND = {"global_thresh": MERU_GLOBAL_THRESH, "local_thresh": MERU_LOCAL_THRESH}

# Defaults reproduce the historical (pre-refactor) `hycoclip_loss` entailment
# behaviour exactly: MERU-style half-aperture cones, and no negative-pair
# term. Kept complete (every mode's fields present) for backward
# compatibility with every OTHER caller of hycoclip_loss/entailment_loss
# that doesn't pass an explicit entailment_cfg. The entailment-ablation
# arm configs (configs/arms/) do NOT merge with this: each arm's
# entailment_cfg must be self-sufficient for its OWN aperture.mode (only
# min_radius for meru; only rho_min/theta_max_* for domain) so that
# flipping .aperture.mode on an arm's cfg without also fixing its fields
# raises immediately instead of silently pulling in one of THESE defaults
# (see scripts/test_domain_aperture.py's mode-flip test).
DEFAULT_ENTAILMENT_CFG: DictConfig = OmegaConf.create({
    "aperture": {
        "mode": "meru",
        "min_radius": 0.1,
        "rho_min": 0.4,
        "theta_max_final": math.pi / 6,
        "theta_max_warmup_frac": 0.15,
    },
    "negatives": {
        "mode": "none",
        "gamma": 0.1,
        "lambda_neg": 0.0,
        "lambda_neg_warmup_frac": 0.05,
        "batch_mask_sim_threshold": None,
        "batch_subsample_m": None,
    },
})


# The four parent->child pair types the "reversed"/"batch" negative terms
# evaluate, in the fixed order entailment_loss's branches run them.
NEG_PAIR_TYPES: tuple[str, ...] = ("text_image", "box_text_image", "cross_image", "cross_text")


def resolve_pair_gamma(neg_cfg: DictConfig, pair_name: str):
    """
    Resolve `negatives.gamma` for one pair type. `gamma` is either

      * a single float -- the historical form, applied to all four pair
        types, or
      * a per-pair mapping keyed by `NEG_PAIR_TYPES`, where an entry may be
        a float, or `None` (YAML `null`) to switch that pair type's negative
        term OFF entirely: it then contributes no loss and no gradient and
        is reported as structurally inactive. (m6 uses this for
        `cross_image`: its Xi ~= 91-93 deg is never containable -- arcsin
        caps the aperture at 90 deg and box_image ~= full_image in GRIT --
        so a live term there is dead weight.)

    Returns a float, or `None` meaning "this pair's negative term is
    disabled".
    """
    gamma = neg_cfg.gamma
    if isinstance(gamma, (DictConfig, dict)):
        if pair_name not in gamma:
            raise ValueError(
                f"negatives.gamma is a per-pair mapping without an entry for "
                f"{pair_name!r}; it must have all of {NEG_PAIR_TYPES}."
            )
        return gamma[pair_name]
    return gamma


def entailment_cfg_field_usage(cfg: DictConfig) -> dict[str, bool]:
    """
    Which `entailment_cfg` fields `aperture()`/`enforce_domain()`/
    `entailment_loss()` actually read, for `cfg`'s CURRENT
    `aperture.mode`/`negatives.mode`. A field mapped to `False` is present
    in the config but not read for this mode combination -- e.g. `rho_min`
    in a meru arm, `min_radius` in a domain arm, or any `negatives.*` field
    beyond `mode` when `negatives.mode == "none"`.

    (`eps`/`global_thresh`/`local_thresh` are not listed: they are plain
    Python constants above, not config fields, precisely so there is
    nothing here to be silently absent or defaulted.)

    This is a static table keyed on the two mode fields, not a runtime
    access trace: it is accurate as long as it is kept in sync with
    `aperture()`, `enforce_domain()`, and `entailment_loss()` above, which
    live in this same module.
    """
    ap_mode = cfg.aperture.mode
    neg_mode = cfg.negatives.mode
    neg_active = neg_mode in ("reversed", "batch")
    return {
        "aperture.mode": True,
        "aperture.min_radius": ap_mode == "meru",
        "aperture.rho_min": ap_mode == "domain",
        "aperture.theta_max_final": ap_mode == "domain",
        "aperture.theta_max_warmup_frac": ap_mode == "domain",
        "negatives.mode": True,
        "negatives.gamma": neg_active,
        "negatives.lambda_neg": neg_active,
        "negatives.lambda_neg_warmup_frac": neg_active,
        "negatives.batch_mask_sim_threshold": neg_mode == "batch",
        "negatives.batch_subsample_m": neg_mode == "batch",
        "negatives.hard_k": neg_mode == "batch",
        "negatives.detach_aperture": neg_mode == "batch",
    }


def theta_max_at(step: int, total_steps: int, cfg: DictConfig) -> float:
    """
    Domain-mode aperture angle schedule: linear anneal from `pi/2` down to
    `cfg.theta_max_final`, over the first `cfg.theta_max_warmup_frac` of
    `total_steps`. At `theta_max == pi/2` the domain aperture is exactly
    `arcsin(rho_min / rho)`, i.e. MERU with `min_radius = rho_min / 2` -- so
    training starts adjacent to the meru-mode regime. `cfg.rho_min` itself is
    fixed from step 0 and never annealed (see `enforce_domain`).

    A no-op (`pi/2`) whenever `cfg.mode != "domain"`.
    """
    if cfg.mode != "domain":
        return math.pi / 2
    warm = max(1, int(cfg.theta_max_warmup_frac * total_steps))
    t = min(1.0, step / warm)
    return (1.0 - t) * (math.pi / 2) + t * cfg.theta_max_final


def k_eff(cfg: DictConfig, theta_max: float) -> float:
    """
    MERU-equivalent constant `0.5 * rho_min * sin(theta_max)`, for comparing
    a domain-mode run against meru-mode's `K = min_radius` and for periodic
    logging (see `hycoclip.diagnostics`).
    """
    return 0.5 * cfg.rho_min * math.sin(theta_max)


def lambda_neg_at(step: int, total_steps: int, cfg: DictConfig) -> float:
    """
    Negative-term weight schedule: linear ramp from `0` up to `cfg.lambda_neg`
    over the first `cfg.lambda_neg_warmup_frac` of `total_steps`.

    A no-op (`0.0`) whenever `cfg.mode == "none"`.
    """
    if cfg.mode == "none":
        return 0.0
    warm = max(1, int(cfg.lambda_neg_warmup_frac * total_steps))
    return cfg.lambda_neg * min(1.0, step / warm)


def enforce_domain(x_space: torch.Tensor, curv, cfg: DictConfig) -> torch.Tensor:
    """
    Push every point's tangent-space norm out so its hyperbolic radius
    `rho = sqrt(curv) * ||x_space||` is at least `cfg.rho_min`:

        x <- x * (1 + (rho_min / sqrt(curv)) / ||x_space||)
        => ||x||_new = ||x_space|| + rho_min / sqrt(curv)
        => rho_new = sqrt(curv) * ||x||_new >= rho_min

    A no-op whenever `cfg.mode != "domain"` -- every existing (meru-mode)
    model and checkpoint is unaffected. Must be called exactly once, on the
    space component AFTER alpha scaling and BEFORE `exp_map0`, so the
    contrastive loss and the entailment loss see the same embeddings (see
    `MERU.encode_image`/`encode_text` in `hycoclip/models2.py`). Uses
    `L.safe_norm`, not `torch.norm`, so the gradient stays finite at
    `x_space = 0`.

    Args:
        x_space: Tensor of shape `(B, D)`, space components in the tangent
            space at the hyperboloid vertex, after alpha scaling.
        curv: Positive scalar denoting negative hyperboloid curvature.
        cfg: Aperture sub-config (`entailment.aperture.*`).
    """
    if cfg.mode != "domain":
        return x_space
    shift = cfg.rho_min / curv.sqrt()
    return x_space * (1.0 + shift / L.safe_norm(x_space, keepdim=True))


# Domain-mode floor-activation counters: how often aperture()'s domain
# branch had to clamp `rho` up to `rho_min` (see aperture() below). Kept as
# on-device tensors and incremented with plain tensor ops so this costs no
# GPU sync on the hot path -- unlike a per-step `assert ...item() <= ...`
# check, which would force one every forward call. Read (and reset) with
# `read_and_reset_domain_floor_stats()`, meant to be called periodically
# (e.g. once per diagnostics snapshot -- see `hycoclip.diagnostics`), not
# every step. Process-local: under DDP each rank accumulates its own count.
_domain_floor_hits = torch.zeros((), dtype=torch.long)
_domain_floor_total = torch.zeros((), dtype=torch.long)


def read_and_reset_domain_floor_stats() -> tuple[int, int]:
    """
    Read `(hits, total)` accumulated since the last call (or since process
    start), then reset both counters to zero. The one `.item()` sync this
    performs is intentionally not on the training hot path.
    """
    global _domain_floor_hits, _domain_floor_total
    hits, total = _domain_floor_hits.item(), _domain_floor_total.item()
    _domain_floor_hits.zero_()
    _domain_floor_total.zero_()
    return hits, total


def aperture(x_space: torch.Tensor, curv, cfg: DictConfig, theta_max: float) -> torch.Tensor:
    """
    Compute the threshold value that an exterior angle is compared against in
    the entailment hinge loss.

    Args:
        x_space: Space components of the parent vectors on the hyperboloid.
        curv: Positive scalar denoting negative hyperboloid curvature.
        cfg: Aperture sub-config (`entailment.aperture.*`), with field `mode`
            in {"meru", "domain"}.
        theta_max: In "meru" mode, a multiplier applied to the raw
            half-aperture (e.g. the global/local aperture threshold). In
            "domain" mode, the current aperture-angle cap itself (radians,
            from `theta_max_at`) -- domain mode has no separate "unscaled"
            aperture, `theta_max` bounds it directly via `sin(theta_max)`.
    """
    if cfg.mode == "meru":
        return theta_max * L.half_aperture(
            x_space, curv, min_radius=cfg.min_radius, eps=MERU_HALF_APERTURE_EPS
        )
    elif cfg.mode == "domain":
        global _domain_floor_hits, _domain_floor_total
        # x_space is expected to already have been through enforce_domain()
        # (rho >= rho_min for any non-degenerate input). The clamp below is
        # not "hiding" an out-of-range arcsin argument in the normal regime
        # (it is a no-op whenever rho >= rho_min, which enforce_domain
        # guarantees away from x_space == 0): it exists specifically for the
        # x_space == 0 edge case, where enforce_domain cannot push rho up to
        # rho_min (a zero vector has no direction to push along) -- there,
        # flooring rho keeps arg == sin(theta_max) exactly (aper ==
        # theta_max) with a finite, well-defined gradient, instead of
        # asin() of an unbounded argument. Every activation is counted
        # rather than asserted on, so it stays visible without a per-step
        # GPU sync.
        rho = curv.sqrt() * L.safe_norm(x_space)
        s = math.sin(theta_max)
        rho_floored = torch.clamp(rho, min=cfg.rho_min)
        arg = s * cfg.rho_min / rho_floored

        with torch.no_grad():
            if _domain_floor_hits.device != rho.device:
                _domain_floor_hits = _domain_floor_hits.to(rho.device)
                _domain_floor_total = _domain_floor_total.to(rho.device)
            _domain_floor_hits += (rho < cfg.rho_min).sum()
            _domain_floor_total += rho.numel()

        return torch.asin(arg)
    else:
        raise ValueError(f"Unknown aperture cfg.mode: {cfg.mode!r}")


def negative_slack(mode: str, p: torch.Tensor, ch: torch.Tensor, curv, aperture_cfg: DictConfig, theta_max: float) -> torch.Tensor:
    """
    Negative-term "slack": a negative is active (contributes a positive
    hinge) exactly when `slack < gamma`. Shared by `entailment_loss`'s
    "reversed"/"batch" branches, `hycoclip.diagnostics` (active-fraction
    logging), and `scripts/calibrate.py` (percentile-based gamma exploration
    and the ||grad L_neg|| measurement) -- one formula, everywhere.

        "reversed": Xi(ch, p) - aper(ch)                  , shape (B,)
        "batch":    Xi(p_i, ch_j) - aper(p_i), j arbitrary , shape (B, B)
                    (diagonal NOT masked here -- callers that want the
                    B*(B-1) off-diagonal candidates mask it themselves,
                    since what counts as a valid candidate differs by
                    caller, e.g. calibrate.py wants it flattened,
                    _batch_negative_term wants the 2D mask alongside a
                    similarity/subsample mask.)
    """
    if mode == "reversed":
        return L.oxy_angle(ch, p, curv) - aperture(ch, curv, aperture_cfg, theta_max)
    elif mode == "batch":
        Xi = L.pairwise_oxy_angle(p, ch, curv)  # (B, B); Xi[i, j] = angle at p_i towards ch_j
        ap_p = aperture(p, curv, aperture_cfg, theta_max)  # (B,)
        return Xi - ap_p[:, None]
    else:
        raise ValueError(f"Unknown negatives mode for negative_slack: {mode!r}")


def _batch_negative_term(p_local: torch.Tensor, ch_global: torch.Tensor, self_idx: torch.Tensor, curv, cfg: DictConfig, theta_max: float, gamma=None):
    """
    `cfg.negatives.mode == "batch"`, one pair type:

        L_neg_B(i) = mean_{j != self_idx[i], kept} relu(aper(p_i) + gamma - Xi(p_i, ch_j))

    Argument order to `Xi` (`L.pairwise_oxy_angle`) is `(p_i, ch_j)` -- the
    SAME direction as the positive term (unlike "reversed"): other samples'
    children must fall outside p_i's cone.

    `p_local` is this RANK's own local anchors, `(B_local, D)`; `ch_global`
    is the ALL-GATHERED candidate pool, `(B_global, D)` -- the SAME
    local-anchor / all-gathered-candidate pattern hycoclip_loss's own
    contrastive logits use (`text_logits = -pairwise_dist(text_feats,
    all_image_feats)`), so the negative pool is identical in size and
    composition to what the positive (contrastive) term already draws from:
    `B_global` is `total_batch_size`, not the per-GPU shard, independent of
    world_size. `self_idx[i]` is the column of `ch_global` holding anchor
    i's own true positive (mirrors `get_targets`: `local_i + rank *
    B_local`), excluded as a candidate negative for itself -- NOT
    necessarily the diagonal, since `p_local` and `ch_global` are generally
    different shapes.

    `L.pairwise_oxy_angle` builds the whole `(B_local, B_global)` matrix via
    a matmul (`pairwise_inner`, `p @ ch.T`) -- the same pattern
    `hycoclip_loss`'s own contrastive logits already use (`-L.pairwise_dist`)
    -- so it never materializes a `(B_local, B_global, D)` intermediate
    (~1.2 GB at B=768, D=512 for a naive per-pair broadcast-expand); no
    manual row-chunking is needed (see scripts/calibrate.py's peak-memory
    report for the real B=768 numbers).

    Returns `(per_pair_loss, frac_masked_by_sim | None, m_used | None, B_global)`.

    Two optional knobs (both read with `.get`, so a cfg / checkpoint
    config.yaml that predates them behaves exactly as before):

      * `negatives.detach_aperture` (default False): use `aper(p_i).detach()`
        here, so the negative term cannot shrink the parent's cone (omega)
        by pulling p_i outward -- it can only move the angle Xi. The
        positive term's aperture keeps its gradient.
      * `negatives.hard_k` (default None): instead of the mean over every
        kept candidate, take the mean over the `hard_k` candidates with the
        LARGEST violation per anchor (hardest negatives), inactive ones
        included as zeros. Applied after the similarity / subsample masks.

    `gamma` defaults to `cfg.negatives.gamma` (the scalar form) when not
    given -- direct callers/tests keep working unchanged. `entailment_loss`
    passes the per-pair-resolved value explicitly (see `resolve_pair_gamma`).
    """
    B_local, B_global = p_local.shape[0], ch_global.shape[0]
    if gamma is None:
        gamma = cfg.negatives.gamma

    if cfg.negatives.get("detach_aperture", False):
        Xi = L.pairwise_oxy_angle(p_local, ch_global, curv)  # (B_local, B_global)
        slack = Xi - aperture(p_local, curv, cfg.aperture, theta_max).detach()[:, None]
    else:
        slack = negative_slack("batch", p_local, ch_global, curv, cfg.aperture, theta_max)  # (B_local, B_global)
    viol = torch.clamp(gamma - slack, min=0)

    cand_mask = torch.ones(B_local, B_global, dtype=torch.bool, device=p_local.device)
    cand_mask.scatter_(1, self_idx.view(-1, 1), False)  # mask each anchor's own true positive
    off_diag = cand_mask.sum().item()

    frac_masked = None
    if cfg.negatives.batch_mask_sim_threshold is not None:
        # Same similarity convention as hycoclip_loss's own contrastive
        # logits (-pairwise_dist): guards against penalizing a same-batch
        # child that is actually a plausible positive for p_i (a false
        # negative), by excluding (i, j) pairs that are already "close".
        sim = -L.pairwise_dist(p_local, ch_global, curv)
        cand_mask = cand_mask & (sim <= cfg.negatives.batch_mask_sim_threshold)
        frac_masked = 1.0 - (cand_mask.sum().item() / max(1, off_diag))

    m_used = None
    if cfg.negatives.batch_subsample_m is not None:
        m_used = min(cfg.negatives.batch_subsample_m, B_global - 1)
        # Uniform random subsample per anchor row, vectorized (no hard-
        # negative mining: candidates are ranked by random priority, never
        # by violation magnitude). Invalid candidates get priority -1 so a
        # valid one is always preferred; `cand_mask &` below then drops any
        # selected index that was still invalid (only possible when a row
        # has fewer than m_used valid candidates to begin with).
        priority = torch.rand(B_local, B_global, device=p_local.device, dtype=slack.dtype).masked_fill(~cand_mask, -1.0)
        _, idx = priority.topk(m_used, dim=1)
        subsample_mask = torch.zeros_like(cand_mask).scatter_(1, idx, True)
        cand_mask = cand_mask & subsample_mask

    hard_k = cfg.negatives.get("hard_k", None)
    if hard_k is not None:
        k = min(int(hard_k), B_global - 1)
        # Rank by violation (detached: selection only, the gradient flows
        # through viol itself); invalid candidates get -1 so a valid one --
        # even with viol == 0 -- is always preferred.
        _, idx = viol.detach().masked_fill(~cand_mask, -1.0).topk(k, dim=1)
        cand_mask = cand_mask & torch.zeros_like(cand_mask).scatter_(1, idx, True)

    denom = cand_mask.sum(dim=1).clamp(min=1)  # MEAN over kept negatives, never sum
    per_anchor = (viol * cand_mask).sum(dim=1) / denom
    return per_anchor.mean(), frac_masked, m_used, B_global


@torch.autocast(device_type=_device_type, enabled=False)
def entailment_loss(
    text_feats, image_feats, box_text_feats, box_image_feats, _curv,
    cfg: DictConfig = DEFAULT_ENTAILMENT_CFG,
    step: int = 0, total_steps: int = 1,
    all_image_feats=None, all_text_feats=None,
    all_box_image_feats=None, all_box_text_feats=None, _rank: int = 0,
    box_area_ratio=None,
):
    """
    HyCoCLIP entailment loss: text/box-text should entail their matching
    image/box-image, and each box should entail its parent (whole) modality.

    Args:
        cfg: Entailment sub-config (`entailment.*`) with fields `aperture.*`
            and `negatives.*`. `cfg.negatives.mode` must be in
            {"none", "reversed", "batch"}.
        step, total_steps: Current / total training steps. Used when
            `cfg.aperture.mode == "domain"` to evaluate the `theta_max`
            anneal schedule, and when `cfg.negatives.mode != "none"` to
            evaluate the `lambda_neg` ramp; ignored otherwise, so the
            defaults (0, 1) never change meru-mode / mode="none" behaviour.
        all_image_feats, all_text_feats, all_box_image_feats,
            all_box_text_feats, _rank: Required (must not be None) when
            `cfg.negatives.mode == "batch"` -- the ALL-GATHERED (across DDP
            processes) counterparts of image_feats/text_feats/
            box_image_feats/box_text_feats, and this process's rank. Batch
            negatives are drawn from these, not from `text_feats` etc.
            themselves, so the negative pool matches hycoclip_loss's own
            contrastive term (same feature set, size = total_batch_size,
            independent of world_size) rather than silently shrinking to
            the per-GPU local shard. Ignored (may be left None) for every
            other mode.
        box_area_ratio: (B_local,) drawn-box area / image area. Required
            when `cfg.full_crop_threshold` is set: rows with ratio >=
            threshold get a 0 box_image -> image hinge, still divided by
            B_local. Ignored otherwise.

    Returns:
        Dict with the four named positive-term components and their combined
        `entailment_loss` (`L_pos`, unchanged baseline formula -- see
        below), matching the historical `hycoclip_loss` logging. Plus
        `K_eff` when `cfg.aperture.mode == "domain"`, and the four named
        negative-term components, `negatives_loss` (`L_neg`) and `lambda_neg`
        when `cfg.negatives.mode != "none"` (plus, for `mode == "batch"`,
        `{pair}_neg_frac_masked` when `batch_mask_sim_threshold` is set and
        `batch_subsample_m` when set).
    """
    if cfg.negatives.mode not in ("none", "reversed", "batch"):
        raise ValueError(f"Unknown negatives.mode: {cfg.negatives.mode!r}")

    # Force fp32 through the whole entailment path (aperture's arcsin, Xi
    # ==oxy_angle's atan2/sinh-family ops, all the relu hinges) regardless of
    # the encoder's own dtype under train.amp=True. The @torch.autocast(...,
    # enabled=False) decorator above only stops *this* scope from casting
    # ops down -- it does NOT retroactively upcast a tensor that arrives
    # already fp16/bf16 (verified empirically: a downcast leaf tensor stays
    # downcast through asin/norm/etc. even inside a nested
    # autocast(dtype=float32, enabled=True) region, which is what every
    # function in hycoclip/lorentz.py and the rest of this file uses -- that
    # existing repo-wide pattern only protects a tensor that is already
    # fp32 by the time it gets here). The explicit .float() below is what
    # actually guarantees it.
    text_feats = text_feats.float()
    image_feats = image_feats.float()
    box_text_feats = box_text_feats.float()
    box_image_feats = box_image_feats.float()
    _curv = _curv.float() if torch.is_tensor(_curv) else _curv
    if all_image_feats is not None:
        all_image_feats = all_image_feats.float()
    if all_text_feats is not None:
        all_text_feats = all_text_feats.float()
    if all_box_image_feats is not None:
        all_box_image_feats = all_box_image_feats.float()
    if all_box_text_feats is not None:
        all_box_text_feats = all_box_text_feats.float()

    if cfg.aperture.mode == "domain":
        # Domain mode has no separate global/local threshold: one annealed
        # angle caps every pair type (see reference entailment_loss()).
        theta_max = theta_max_at(step, total_steps, cfg.aperture)
        global_theta, local_theta = theta_max, theta_max
    else:
        theta_max = None
        global_theta, local_theta = MERU_GLOBAL_THRESH, MERU_LOCAL_THRESH

    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _ap = aperture(text_feats, _curv, cfg.aperture, global_theta)
    text_image_entailment_loss = torch.clamp(_angle - _ap, min=0).mean()

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_ap = aperture(box_text_feats, _curv, cfg.aperture, global_theta)
    box_text_image_entailment_loss = torch.clamp(_box_angle - _box_ap, min=0).mean()

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_ap = aperture(box_image_feats, _curv, cfg.aperture, local_theta)
    _cross_image_hinge = torch.clamp(_cross_image_angle - _box_image_ap, min=0)
    # Optional (`full_crop_threshold`, default off): a near-full crop is not a
    # more general view of the image, so its box_image -> image hinge is zeroed.
    # The mean still divides by B_local, so the other rows keep their weight.
    full_crop_threshold = cfg.get("full_crop_threshold", None)
    if full_crop_threshold is not None:
        if box_area_ratio is None:
            raise ValueError("entailment_cfg.full_crop_threshold is set but no box_area_ratio was given "
                             "(dataset.mapper.box_area_folder must be set).")
        _cross_image_hinge = _cross_image_hinge * (box_area_ratio.to(_cross_image_hinge.device) < full_crop_threshold)
    cross_image_entailment_loss = _cross_image_hinge.mean()

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_ap = aperture(box_text_feats, _curv, cfg.aperture, local_theta)
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _box_text_ap, min=0).mean()

    # Positive term: UNCHANGED from the baseline. Same four relu(angle - aper)
    # hinges, same 0.5*sum aggregation -- an existing M0 checkpoint was
    # trained against exactly this, in every arm (meru or domain aperture,
    # negatives on or off), so it must stay bit-identical.
    pos_sum = (
        text_image_entailment_loss
        + box_text_image_entailment_loss
        + cross_image_entailment_loss
        + cross_text_entailment_loss
    )
    # Optional fifth pair (`pos_box_text_image`, default off): box text entails
    # the FULL image, h(Tbox ⊒ I) = mean_i relu(Xi(Tbox_i, I_i) - omega(Tbox_i)).
    # Same per-pair weight (0.5) and mean as the four above, so theirs are
    # unchanged; aperture = the box_text_image pair's own (global_theta). No
    # negative term and no logging key for it.
    if cfg.get("pos_box_text_image", False):
        _box_text_full_image_angle = L.oxy_angle(box_text_feats, image_feats, _curv)
        pos_sum = pos_sum + torch.clamp(_box_text_full_image_angle - _box_ap, min=0).mean()
    total = 0.5 * pos_sum

    result = {
        "text_image_entailment_loss": text_image_entailment_loss,
        "box_text_image_entailment_loss": box_text_image_entailment_loss,
        "cross_image_entailment_loss": cross_image_entailment_loss,
        "cross_text_entailment_loss": cross_text_entailment_loss,
        "entailment_loss": total,
    }
    if cfg.aperture.mode == "domain":
        result["K_eff"] = k_eff(cfg.aperture, theta_max)

    if cfg.negatives.mode == "reversed":
        # L_neg_A = relu(aper(child) + gamma - Xi(child, parent)): argument
        # order to oxy_angle is (child, parent), REVERSED relative to the
        # positive term's Xi(parent, child) above -- the parent must not sit
        # inside the child's cone (widened by gamma). oxy_angle itself is
        # untouched, only called with swapped arguments.
        #
        # Deliberately NOT Ganea et al.'s published form
        # max(0, gamma - max(0, Xi - aper)): that inner clip zeroes the
        # gradient for a negative that is already strictly inside the cone
        # (Xi - aper < 0) -- exactly the case a negative-pair loss exists to
        # push back out. We drop the inner clip.
        #
        # gamma is per-pair-resolved (see resolve_pair_gamma): a None entry
        # switches that pair's term off (contributes a 0 with no grad).
        _zero = text_feats.new_zeros(())
        _neg_active = {}

        def _reversed_term(pair_name, child, parent, theta):
            g = resolve_pair_gamma(cfg.negatives, pair_name)
            _neg_active[pair_name] = g is not None
            if g is None:
                return _zero
            return torch.clamp(
                g - negative_slack("reversed", child, parent, _curv, cfg.aperture, theta), min=0
            ).mean()

        text_image_neg_loss = _reversed_term("text_image", text_feats, image_feats, global_theta)
        box_text_image_neg_loss = _reversed_term("box_text_image", box_text_feats, box_image_feats, global_theta)
        cross_image_neg_loss = _reversed_term("cross_image", box_image_feats, image_feats, local_theta)
        cross_text_neg_loss = _reversed_term("cross_text", box_text_feats, text_feats, local_theta)

        # sum_pairs mean(L_neg): a plain sum across the four pair types (no
        # 0.5 factor -- that factor is specific to the positive term's
        # existing baseline aggregation above, not part of this new term).
        negatives_total = (
            text_image_neg_loss
            + box_text_image_neg_loss
            + cross_image_neg_loss
            + cross_text_neg_loss
        )

        result["text_image_neg_loss"] = text_image_neg_loss
        result["box_text_image_neg_loss"] = box_text_image_neg_loss
        result["cross_image_neg_loss"] = cross_image_neg_loss
        result["cross_text_neg_loss"] = cross_text_neg_loss
        result["negatives_loss"] = negatives_total
        result["lambda_neg"] = lambda_neg_at(step, total_steps, cfg.negatives)
        result["negatives_active_pairs"] = _neg_active

    elif cfg.negatives.mode == "batch":
        # L_neg_B(i) = mean_{j != self, kept} relu(aper(p_i) + gamma - Xi(p_i, ch_j)).
        # Same (parent, child) argument order as the positive term (unlike
        # "reversed"): other samples' children must fall outside p_i's cone.
        #
        # Negatives are drawn from the ALL-GATHERED tensors, not the local
        # text_feats/image_feats/box_*_feats -- matching hycoclip_loss's own
        # contrastive term, which computes its similarity matrix as local
        # anchors against the all-gathered pool (`text_logits =
        # -pairwise_dist(text_feats, all_image_feats)`). If this used the
        # local-only tensors instead, the negative pool would silently
        # shrink to the per-GPU shard (world_size-dependent) instead of the
        # full total_batch_size the calibration in configs/arms/_frozen.py
        # assumes.
        if any(t is None for t in (all_image_feats, all_text_feats, all_box_image_feats, all_box_text_feats)):
            raise ValueError(
                "negatives.mode='batch' requires all_image_feats, all_text_feats, "
                "all_box_image_feats, and all_box_text_feats (the DDP all-gathered "
                "features) -- got at least one None. See hycoclip.models2.HyCoCLIP.forward."
            )
        B_local = text_feats.shape[0]
        self_idx = torch.arange(B_local, device=text_feats.device) + _rank * B_local

        # gamma is per-pair-resolved (see resolve_pair_gamma). A None entry
        # switches that pair type's negative term off entirely -- no
        # _batch_negative_term call, a 0 with no gradient, b_eff / frac_masked
        # left None, and negatives_active_pairs[pair] == False (m6 does this
        # for cross_image). See _batch_negative_term for the
        # (B_local, B_global) matrix construction, diagonal/similarity/
        # subsample masking, and the "mean, never sum" normalisation.
        _zero = text_feats.new_zeros(())
        _neg_active = {}

        def _batch_term(pair_name, p_local, ch_global, theta):
            g = resolve_pair_gamma(cfg.negatives, pair_name)
            _neg_active[pair_name] = g is not None
            if g is None:
                return _zero, None, None, None
            return _batch_negative_term(p_local, ch_global, self_idx, _curv, cfg, theta, gamma=g)

        text_image_neg_loss, ti_frac, m_used, b_eff_1 = _batch_term(
            "text_image", text_feats, all_image_feats, global_theta
        )
        box_text_image_neg_loss, bti_frac, _, b_eff_2 = _batch_term(
            "box_text_image", box_text_feats, all_box_image_feats, global_theta
        )
        cross_image_neg_loss, ci_frac, _, b_eff_3 = _batch_term(
            "cross_image", box_image_feats, all_image_feats, local_theta
        )
        cross_text_neg_loss, ct_frac, _, b_eff_4 = _batch_term(
            "cross_text", box_text_feats, all_text_feats, local_theta
        )

        # sum_pairs mean(L_neg): same plain-sum aggregation as "reversed"
        # (disabled pair types contribute an exact 0 with no grad).
        negatives_total = (
            text_image_neg_loss
            + box_text_image_neg_loss
            + cross_image_neg_loss
            + cross_text_neg_loss
        )

        result["text_image_neg_loss"] = text_image_neg_loss
        result["box_text_image_neg_loss"] = box_text_image_neg_loss
        result["cross_image_neg_loss"] = cross_image_neg_loss
        result["cross_text_neg_loss"] = cross_text_neg_loss
        result["negatives_loss"] = negatives_total
        result["lambda_neg"] = lambda_neg_at(step, total_steps, cfg.negatives)
        result["negatives_active_pairs"] = _neg_active
        # Effective negative-pool size per pair type -- log this and assert
        # it equals total_batch_size at the training-script level (this
        # function doesn't know the configured total_batch_size, only what
        # it was actually handed). None for a disabled pair type.
        result["batch_effective_B"] = {
            "text_image": b_eff_1, "box_text_image": b_eff_2,
            "cross_image": b_eff_3, "cross_text": b_eff_4,
        }
        if cfg.negatives.batch_mask_sim_threshold is not None:
            for _pair, _f in (("text_image", ti_frac), ("box_text_image", bti_frac),
                              ("cross_image", ci_frac), ("cross_text", ct_frac)):
                if _f is not None:  # None == that pair type is disabled
                    result[f"{_pair}_neg_frac_masked"] = _f
        if cfg.negatives.batch_subsample_m is not None and m_used is not None:
            result["batch_subsample_m"] = m_used

    return result


def get_targets(batch_size, device, rank):
    """
    Returns the target indices for contrastive loss.
    The targets are shifted according to the rank of the GPU process.
    """
    targets = torch.arange(batch_size, device=device)
    targets = targets + batch_size * rank
    return targets

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def clip_loss(image_logits, text_logits, _rank, _scale, *args, **kwargs):
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    loss = 0.5 * (
        nn.functional.cross_entropy(image_logits, targets)
        + nn.functional.cross_entropy(text_logits, targets)
    )
    
    return {
        "loss": loss,
        "logging": {"contrastive_loss": loss, "logit_scale": _scale},
    }

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def meru_loss(image_feats, text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0):
    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = 0.5 * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
    )

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

    loss = contrastive_loss
    if entail_weight > 0:
        loss = loss + entail_weight * entailment_loss

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }
    
# @torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
# def meru_with_boxes_loss(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats,
#                          all_box_image_feats, all_box_text_feats, _curv, _rank, _scale, entail_weight=1.0):
#     text_image_loss = meru_loss(image_feats, text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight)
#     box_text_image_loss = meru_loss(box_image_feats, box_text_feats, all_box_image_feats, all_box_text_feats, _curv, _rank, _scale, entail_weight)
    
#     loss = 0.5 * (text_image_loss["loss"] + box_text_image_loss["loss"])

#     return {
#         "loss": loss,
#         "logging": {
#             "contrastive_loss": 0.5 * (text_image_loss["logging"]["contrastive_loss"] + box_text_image_loss["logging"]["contrastive_loss"]),
#             "entailment_loss": 0.5 * (text_image_loss["logging"]["entailment_loss"] + box_text_image_loss["logging"]["entailment_loss"]),
#             "logit_scale": _scale,
#             "curv": _curv,
#         },
#     }

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_loss(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0, entailment_cfg=None, step=0, total_steps=1, all_box_image_feats=None, all_box_text_feats=None, contrastive_logits="distance", box_area_ratio=None):
    """
    Computes the HyCoCLIP loss.

    `contrastive_logits` picks the contrastive similarity: "distance" (default,
    -d_L) or "spatial_cosine" (cosine of the spatial components). Both are
    multiplied by `_scale`. The entailment terms are the same in both cases.
    `box_area_ratio` is passed on to `entailment_loss` (see `full_crop_threshold`).

    `step`/`total_steps` only matter when `entailment_cfg.aperture.mode ==
    "domain"` (they drive the `theta_max` anneal) or `entailment_cfg.negatives.
    mode == "reversed"` (they drive the `lambda_neg` ramp); ignored
    otherwise, so the defaults never change meru-mode / mode="none"
    behaviour. `all_box_image_feats`/`all_box_text_feats` (the DDP
    all-gathered box features) are required (must not be None) when
    `entailment_cfg.negatives.mode == "batch"`; unused (and fine to leave
    None) otherwise -- see `entailment_loss`.

    Total loss: `L_CLIP + entail_weight * L_pos [+ lambda_neg * L_neg]`, with
    `L_pos` and `L_neg` (when present) always logged as separate scalars,
    never folded into a single "entailment" number.
    """
    if entailment_cfg is None:
        entailment_cfg = DEFAULT_ENTAILMENT_CFG

    # Compute logits for contrastive loss.
    if contrastive_logits == "distance":
        image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
        text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
        box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
        box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)
    elif contrastive_logits == "spatial_cosine":
        def _cos(x, y):
            return nn.functional.normalize(x, dim=-1) @ nn.functional.normalize(y, dim=-1).T
        image_logits = _cos(image_feats, all_text_feats)
        text_logits = _cos(text_feats, all_image_feats)
        box_image_logits = _cos(box_image_feats, all_text_feats)
        box_text_logits = _cos(box_text_feats, all_image_feats)
    else:
        raise ValueError(f"Unknown contrastive_logits: {contrastive_logits!r}")

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = 0.25 * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
        + nn.functional.cross_entropy(_scale * box_image_logits, targets)
        + nn.functional.cross_entropy(_scale * box_text_logits, targets)
    )

    # Hyperbolic entailment loss: text/box-text should entail matching
    # image/box-image, and boxes should entail their parent modality.
    entailment = entailment_loss(
        text_feats, image_feats, box_text_feats, box_image_feats, _curv,
        entailment_cfg, step=step, total_steps=total_steps,
        all_image_feats=all_image_feats, all_text_feats=all_text_feats,
        all_box_image_feats=all_box_image_feats, all_box_text_feats=all_box_text_feats,
        _rank=_rank, box_area_ratio=box_area_ratio,
    )

    loss = contrastive_loss
    loss = loss + entail_weight * entailment["entailment_loss"]

    logging = {
        "contrastive_loss": contrastive_loss,
        "text_image_entailment_loss": entailment["text_image_entailment_loss"],
        "box_text_image_entailment_loss": entailment["box_text_image_entailment_loss"],
        "cross_image_entailment_loss": entailment["cross_image_entailment_loss"],
        "cross_text_entailment_loss": entailment["cross_text_entailment_loss"],
        "entailment_loss": entailment["entailment_loss"],
        "logit_scale": _scale,
        "curv": _curv,
    }
    if "K_eff" in entailment:
        logging["K_eff"] = entailment["K_eff"]

    # Only touches `loss` when negatives are actually enabled: for
    # mode="none" this whole block is skipped (not just multiplied by a
    # lambda_neg of 0), so there is no extra floating-point op that could
    # perturb the baseline total even by a rounding hair.
    if "negatives_loss" in entailment:
        loss = loss + entailment["lambda_neg"] * entailment["negatives_loss"]
        logging["text_image_neg_loss"] = entailment["text_image_neg_loss"]
        logging["box_text_image_neg_loss"] = entailment["box_text_image_neg_loss"]
        logging["cross_image_neg_loss"] = entailment["cross_image_neg_loss"]
        logging["cross_text_neg_loss"] = entailment["cross_text_neg_loss"]
        logging["negatives_loss"] = entailment["negatives_loss"]
        logging["lambda_neg"] = entailment["lambda_neg"]
        # NOTE: entailment["negatives_active_pairs"] (a dict{pair: bool}) is
        # NOT copied into `logging`, same reason as batch_effective_B below
        # -- train.py formats every logging value with f"{v:.3f}".
        # mode == "batch" only (per-pair keys absent for a disabled pair type):
        for _k in ("text_image_neg_frac_masked", "box_text_image_neg_frac_masked",
                   "cross_image_neg_frac_masked", "cross_text_neg_frac_masked"):
            if _k in entailment:
                logging[_k] = entailment[_k]
        if "batch_subsample_m" in entailment:
            logging["batch_subsample_m"] = entailment["batch_subsample_m"]
        # NOTE: entailment["batch_effective_B"] (a dict of 4 ints, one per
        # pair type) is deliberately NOT copied into `logging` here: every
        # other value in `logging` is a scalar/tensor that train.py formats
        # with f"{value:.3f}", which a dict value would break. It stays
        # available on `entailment` itself (see entailment_loss's
        # docstring) for direct callers/tests; HyCoCLIP.forward logs and
        # asserts it separately (trivial to derive from the all-gathered
        # tensors' own .shape[0], no need to round-trip it through here).

    return {"loss": loss, "logging": logging}


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_loss_repulsion(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0, repulsion_weight=0.1):
    """
    Computes the HyCoCLIP loss with repulsion term to push box embeddings apart.
    Repulsion loss: repulsion_weight * e^(-r) where r is the norm of box embeddings.
    """
    # Get standard HyCoCLIP loss
    base_loss = hycoclip_loss(image_feats, text_feats, box_image_feats, box_text_feats, 
                               all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight)
    
    # Compute repulsion loss: penalize when embeddings are close (small r)
    # r = norm of embeddings
    image_norms = torch.norm(image_feats, dim=-1)  # (batch_size,)
    text_norms = torch.norm(text_feats, dim=-1)    # (batch_size,)
    box_image_norms = torch.norm(box_image_feats, dim=-1)  # (batch_size,)
    box_text_norms = torch.norm(box_text_feats, dim=-1)    # (batch_size,)

    
    # Repulsion term: e^(-r) encourages large norms (dispersal in hyperbolic space)
    # When r is small, e^(-r) is large (high penalty)
    # When r is large, e^(-r) is small (low penalty)
    repulsion_loss = (torch.exp(-box_image_norms) + torch.exp(-box_text_norms) + torch.exp(-image_norms) + torch.exp(-text_norms)).mean()
    
    # Combine losses
    total_loss = base_loss["loss"] + repulsion_weight * repulsion_loss
    
    # Update logging with repulsion loss
    logging = base_loss["logging"].copy()
    logging["repulsion_loss"] = repulsion_loss
    
    return {
        "loss": total_loss,
        "logging": logging,
    }


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_loss_repulsion_poly(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0, repulsion_weight=0.1, repulsion_r0=0.5):
    """
    Computes the HyCoCLIP loss with polynomial repulsion term.
    Repulsion loss: repulsion_weight * max(0, r0 - r)^2 
    where r is the norm of box embeddings and r0 is the target minimum norm (default 0.5).
    
    When r < r0: penalty increases as r decreases (encourages spreading)
    When r >= r0: no penalty (embeddings are already far enough)
    """
    # Get standard HyCoCLIP loss
    base_loss = hycoclip_loss(image_feats, text_feats, box_image_feats, box_text_feats, 
                               all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight)
    
    # Compute polynomial repulsion loss: max(0, r0 - r)^2
    # r = norm of embeddings
    image_norms = torch.norm(image_feats, dim=-1)  # (batch_size,)
    text_norms = torch.norm(text_feats, dim=-1)    # (batch_size,)
    box_image_norms = torch.norm(box_image_feats, dim=-1)  # (batch_size,)
    box_text_norms = torch.norm(box_text_feats, dim=-1)    # (batch_size,)
    
    # Polynomial repulsion: max(0, r0 - r)^2
    # Only penalize when r < r0 (embeddings are too close together)
    repulsion_image = torch.clamp(repulsion_r0 - image_norms, min=0.0) **2
    repulsion_text = torch.clamp(repulsion_r0 - text_norms, min=0.0) **2
    repulsion_image_box = torch.clamp(repulsion_r0 - box_image_norms, min=0.0) **2
    repulsion_text_box = torch.clamp(repulsion_r0 - box_text_norms, min=0.0) **2
    repulsion_loss = (repulsion_image + repulsion_text + repulsion_image_box + repulsion_text_box).mean()
    
    # Combine losses
    total_loss = base_loss["loss"] + repulsion_weight * repulsion_loss
    
    # Update logging with repulsion loss
    logging = base_loss["logging"].copy()
    logging["repulsion_loss"] = repulsion_loss
    
    return {
        "loss": total_loss,
        "logging": logging,
    }


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_deep_loss(image_feats, text_feats, box_image_feats, box_text_feats, hierarchy_feats_list, hier_sample_type, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0):
    """
    Computes the HyCoCLIP loss with extra hierarchical samples from Deep-GRIT.
    """
    
    if hier_sample_type == "ALL":
        # 0.25 --> 0.125 to account for the 4 extra hierarchical samples
        contrastive_loss_weight = 0.125
        # 0.5 --> 0.1667 to account for the 8 extra hierarchical samples
        entailment_loss_weight = 0.1667
    elif hier_sample_type == "SINGLE_RANDOM":
        # randomly sample an index to use as hierarchical sample for both contrastive and entailment loss, if using single random sampling
        random_hier_index = torch.randint(0, len(hierarchy_feats_list), (1, 1)).item()
        # 0.25 --> 0.2 to account for the 1 extra hierarchical sample
        contrastive_loss_weight = 0.2
        # 0.5 --> 0.3333 to account for the 1 extra hierarchical sample
        entailment_loss_weight = 0.3333
    else:
        raise ValueError(f"Unknown hier_sample_type: {hier_sample_type}. Supported types are 'ALL' and 'SINGLE_RANDOM'.")


    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    hier_logits = []
    for hierarchy_feats in hierarchy_feats_list:
        hier_logit = -L.pairwise_dist(hierarchy_feats, all_image_feats, _curv)
        hier_logits.append(hier_logit)

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)


    if hier_sample_type == "ALL":
        # using all hierarchical samples with equal weighting
        hierarchical_contrastive_loss = sum(nn.functional.cross_entropy(_scale * hier_logit, targets) for hier_logit in hier_logits)
    elif hier_sample_type == "SINGLE_RANDOM":
        # randomly sample a single hierarchical sample
        hierarchical_contrastive_loss = nn.functional.cross_entropy(_scale * hier_logits[random_hier_index], targets)

    # 0.25 --> contrastive_loss_weight as defined above
    contrastive_loss = contrastive_loss_weight * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
        + nn.functional.cross_entropy(_scale * box_image_logits, targets)
        + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        + hierarchical_contrastive_loss
    )

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    # _box_text_aperture = L.half_aperture(box_text_feats, _curv)


    _hier_angles = []
    _hier_apertures = []
    _hier_cross_text_angles = []
    for hierarchy_feats in hierarchy_feats_list:
        # compute angle between hierarchy term and box image
        hier_angle = L.oxy_angle(hierarchy_feats, box_image_feats, _curv)
        # aperture of hierarchy term
        hier_aperture = L.half_aperture(hierarchy_feats, _curv)
        # angle between hierarchy term and text
        hier_cross_text_angle = L.oxy_angle(hierarchy_feats, text_feats, _curv)

        _hier_angles.append(hier_angle)
        _hier_apertures.append(hier_aperture)
        _hier_cross_text_angles.append(hier_cross_text_angle)


    # Hyperparameters for apertures
    _global_aperture_thresh = 0.7   # inter-modal
    _local_aperture_thresh = 1.2    # intra-modal

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_text_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()


    # every hier element should entail the box image
    hier_box_image_entailment_loss = [torch.clamp(hier_angle - _global_aperture_thresh * hier_aperture, min=0).mean()
                                      for hier_angle, hier_aperture in zip(_hier_angles, _hier_apertures)]
    
    # every hier element should entail the text
    hier_cross_text_entailment_loss = [torch.clamp(hier_cross_text_angle - _local_aperture_thresh * hier_aperture, min=0).mean()
                                       for hier_cross_text_angle, hier_aperture in zip(_hier_cross_text_angles, _hier_apertures)]

    # using all hierarchical samples
    if hier_sample_type == "ALL":
        # every hier element should entail the box image and every hier element should entail the text
        hierarchical_entailment_loss = sum(loss_term for loss_term in hier_box_image_entailment_loss) + sum(loss_term for loss_term in hier_cross_text_entailment_loss)
    elif hier_sample_type == "SINGLE_RANDOM":
        # randomly sample a single hierarchical sample
        hierarchical_entailment_loss = hier_box_image_entailment_loss[random_hier_index] + hier_cross_text_entailment_loss[random_hier_index]

    # 0.5 --> entailment_loss_weight as defined above
    entailment_loss = entailment_loss_weight * (
        text_image_entailment_loss 
        + box_text_image_entailment_loss 
        + cross_image_entailment_loss 
        + cross_text_entailment_loss

        + hierarchical_entailment_loss
    )

    loss = contrastive_loss
    loss = loss + entail_weight * entailment_loss

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_deep_loss_repulsion_poly(image_feats, text_feats, box_image_feats, box_text_feats, hierarchy_feats_list, hier_sample_type, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0, repulsion_weight=0.1, repulsion_r0=0.5):
    """
    Computes the HyCoCLIP Deep loss with polynomial repulsion term.
    Repulsion loss: repulsion_weight * max(0, r0 - r)^2
    where r is the norm of box embeddings and r0 is the target minimum norm (default 0.5).

    When r < r0: penalty increases as r decreases (encourages spreading)
    When r >= r0: no penalty (embeddings are already far enough)
    """
    # Get standard HyCoCLIP Deep loss
    base_loss = hycoclip_deep_loss(image_feats, text_feats, box_image_feats, box_text_feats,
                                   hierarchy_feats_list, hier_sample_type,
                                   all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight)

    # Compute polynomial repulsion loss: max(0, r0 - r)^2
    # r = norm of embeddings
    # The hierarchy embeddings are deliberately left out: in the entailment cones
    # a small norm is what makes a term general, so repelling them would fight
    # the abstraction ladder the deep loss is trying to build.
    image_norms = torch.norm(image_feats, dim=-1)  # (batch_size,)
    text_norms = torch.norm(text_feats, dim=-1)    # (batch_size,)
    box_image_norms = torch.norm(box_image_feats, dim=-1)  # (batch_size,)
    box_text_norms = torch.norm(box_text_feats, dim=-1)    # (batch_size,)

    # Polynomial repulsion: max(0, r0 - r)^2
    # Only penalize when r < r0 (embeddings are too close together)
    repulsion_image = torch.clamp(repulsion_r0 - image_norms, min=0.0) **2
    repulsion_text = torch.clamp(repulsion_r0 - text_norms, min=0.0) **2
    repulsion_image_box = torch.clamp(repulsion_r0 - box_image_norms, min=0.0) **2
    repulsion_text_box = torch.clamp(repulsion_r0 - box_text_norms, min=0.0) **2
    repulsion_loss = (repulsion_image + repulsion_text + repulsion_image_box + repulsion_text_box).mean()

    # Combine losses
    total_loss = base_loss["loss"] + repulsion_weight * repulsion_loss

    # Update logging with repulsion loss
    logging = base_loss["logging"].copy()
    logging["repulsion_loss"] = repulsion_loss

    return {
        "loss": total_loss,
        "logging": logging,
    }


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hycoclip_deep_cfg_loss(image_feats, text_feats, box_image_feats, box_text_feats, hierarchy_feats_list, hier_sample_type, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0, entailment_cfg=None, step=0, total_steps=1, all_box_image_feats=None, all_box_text_feats=None):
    """
    `hycoclip_deep_loss` with its entailment cones taken from `entailment_cfg`
    instead of hard-coded MERU half-apertures, so a deep (HyperHi5) run can use
    the same aperture/negatives blocks as the fixed/c* arms.

    Same structure and weights as `hycoclip_deep_loss`: contrastive over the 4
    base pairs + the hierarchy term(s), positive entailment over the 4 base
    pairs + hier->box_image (inter-modal) and hier->text (intra-modal), scaled
    by 0.2/0.3333 (SINGLE_RANDOM) or 0.125/0.1667 (ALL). With the default
    (meru) cfg it reproduces `hycoclip_deep_loss`'s positive terms exactly.

    The four base pairs go through `entailment_loss`, so in domain mode they
    use the annealed theta_max cap and, when `negatives.mode != "none"`, carry
    the calibrated negative term (`+ lambda_neg * L_neg`). The hierarchy pairs
    get the positive term only: no gamma is calibrated for them.
    """
    if entailment_cfg is None:
        entailment_cfg = DEFAULT_ENTAILMENT_CFG

    if hier_sample_type == "ALL":
        contrastive_loss_weight = 0.125
        entailment_loss_weight = 0.1667
        hier_indices = range(len(hierarchy_feats_list))
    elif hier_sample_type == "SINGLE_RANDOM":
        contrastive_loss_weight = 0.2
        entailment_loss_weight = 0.3333
        hier_indices = [torch.randint(0, len(hierarchy_feats_list), (1, 1)).item()]
    else:
        raise ValueError(f"Unknown hier_sample_type: {hier_sample_type}. Supported types are 'ALL' and 'SINGLE_RANDOM'.")

    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    hierarchical_contrastive_loss = sum(
        nn.functional.cross_entropy(_scale * -L.pairwise_dist(hierarchy_feats_list[i], all_image_feats, _curv), targets)
        for i in hier_indices
    )
    contrastive_loss = contrastive_loss_weight * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
        + nn.functional.cross_entropy(_scale * box_image_logits, targets)
        + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        + hierarchical_contrastive_loss
    )

    entailment = entailment_loss(
        text_feats, image_feats, box_text_feats, box_image_feats, _curv,
        entailment_cfg, step=step, total_steps=total_steps,
        all_image_feats=all_image_feats, all_text_feats=all_text_feats,
        all_box_image_feats=all_box_image_feats, all_box_text_feats=all_box_text_feats,
        _rank=_rank,
    )

    # Hierarchy pairs, fp32 like entailment_loss (see the note there).
    if entailment_cfg.aperture.mode == "domain":
        theta_max = theta_max_at(step, total_steps, entailment_cfg.aperture)
        global_theta, local_theta = theta_max, theta_max
    else:
        global_theta, local_theta = MERU_GLOBAL_THRESH, MERU_LOCAL_THRESH
    _curv32 = _curv.float() if torch.is_tensor(_curv) else _curv
    _box_image32, _text32 = box_image_feats.float(), text_feats.float()
    hier_box_image_entailment_loss = 0.0
    hier_cross_text_entailment_loss = 0.0
    for i in hier_indices:
        h = hierarchy_feats_list[i].float()
        hier_box_image_entailment_loss = hier_box_image_entailment_loss + torch.clamp(
            L.oxy_angle(h, _box_image32, _curv32) - aperture(h, _curv32, entailment_cfg.aperture, global_theta), min=0
        ).mean()
        hier_cross_text_entailment_loss = hier_cross_text_entailment_loss + torch.clamp(
            L.oxy_angle(h, _text32, _curv32) - aperture(h, _curv32, entailment_cfg.aperture, local_theta), min=0
        ).mean()

    pos_entailment_loss = entailment_loss_weight * (
        entailment["text_image_entailment_loss"]
        + entailment["box_text_image_entailment_loss"]
        + entailment["cross_image_entailment_loss"]
        + entailment["cross_text_entailment_loss"]
        + hier_box_image_entailment_loss
        + hier_cross_text_entailment_loss
    )

    loss = contrastive_loss + entail_weight * pos_entailment_loss

    logging = {
        "contrastive_loss": contrastive_loss,
        "text_image_entailment_loss": entailment["text_image_entailment_loss"],
        "box_text_image_entailment_loss": entailment["box_text_image_entailment_loss"],
        "cross_image_entailment_loss": entailment["cross_image_entailment_loss"],
        "cross_text_entailment_loss": entailment["cross_text_entailment_loss"],
        "hier_box_image_entailment_loss": hier_box_image_entailment_loss,
        "hier_cross_text_entailment_loss": hier_cross_text_entailment_loss,
        "entailment_loss": pos_entailment_loss,
        "logit_scale": _scale,
        "curv": _curv,
    }
    if "K_eff" in entailment:
        logging["K_eff"] = entailment["K_eff"]

    # Same as hycoclip_loss: `loss` is only touched when negatives are on.
    # Non-scalar entries (negatives_active_pairs, batch_effective_B) are not
    # copied -- train.py formats every logging value as a float.
    if "negatives_loss" in entailment:
        loss = loss + entailment["lambda_neg"] * entailment["negatives_loss"]
        for _k in ("text_image_neg_loss", "box_text_image_neg_loss", "cross_image_neg_loss",
                   "cross_text_neg_loss", "negatives_loss", "lambda_neg",
                   "text_image_neg_frac_masked", "box_text_image_neg_frac_masked",
                   "cross_image_neg_frac_masked", "cross_text_neg_frac_masked",
                   "batch_subsample_m"):
            if _k in entailment:
                logging[_k] = entailment[_k]

    return {"loss": loss, "logging": logging}


# Score-weighted hierarchy chain (`models2.HyCoCLIPHierChain`). Every field is
# required in the config's `hier` block; nothing is defaulted.
HIER_CHAIN_FIELDS: tuple[str, ...] = (
    "lambda_chain", "lambda_rad", "delta", "s0", "eta_hi", "eta_lo",
    "use_scores", "eta_mode", "use_proposed", "top_floor_delta", "d2_weight",
)
# Optional `hier` fields, filled in with these off-defaults when absent (configs
# and checkpoints from before they existed keep their exact loss):
#   caption_link: one extra link per annotated box, child = caption T, parent = box text.
#   box_text_floor_delta / _lambda: floor guard on every local box text (models2).
HIER_CHAIN_OPTIONAL: dict = {"caption_link": False, "box_text_floor_delta": 0.0, "box_text_floor_lambda": 0.0}


def check_hier_chain_cfg(cfg, aperture_cfg: DictConfig) -> DictConfig:
    """
    Validate a `hier` block against the run's aperture config; returns it as a
    DictConfig. The cone check uses the strictest case, theta_max at its initial
    pi/2, where omega(rho_min) = asin(rho_min / sinh(rho_min)) (76.8 deg at 0.4):
    `eta_hi * omega` must stay below pi/2 or the hinge could never be satisfied.
    """
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg))
    missing = [f for f in HIER_CHAIN_FIELDS if f not in cfg]
    if missing:
        raise ValueError(f"hier config is missing {missing}")
    for field, default in HIER_CHAIN_OPTIONAL.items():
        if field not in cfg:
            cfg[field] = default
    if cfg.box_text_floor_delta < 0 or (cfg.box_text_floor_delta > 0 and cfg.box_text_floor_lambda <= 0):
        raise ValueError(f"hier.box_text_floor_delta={cfg.box_text_floor_delta} needs delta >= 0, and "
                         f"box_text_floor_lambda > 0 when delta > 0 (got {cfg.box_text_floor_lambda})")
    if aperture_cfg.mode != "domain":
        raise ValueError(f"hier_chain_loss needs aperture.mode='domain' (got {aperture_cfg.mode!r})")
    if cfg.eta_mode not in ("score", "const"):
        raise ValueError(f"hier.eta_mode must be 'score' or 'const' (got {cfg.eta_mode!r})")
    if not 0.0 <= cfg.s0 < 1.0:
        raise ValueError(f"hier.s0 must be in [0, 1) (got {cfg.s0})")
    worst = cfg.eta_hi * math.asin(math.sin(math.pi / 2) * aperture_cfg.rho_min / math.sinh(aperture_cfg.rho_min))
    if not worst < math.pi / 2:
        raise ValueError(f"hier.eta_hi={cfg.eta_hi} makes eta_hi * omega(rho_min) = {math.degrees(worst):.1f} deg "
                         f">= 90 deg at theta_max = pi/2; the chain hinge could never be satisfied.")
    return cfg


def hier_radius(x: torch.Tensor, curv) -> torch.Tensor:
    """u(x) = asinh(sqrt(c) * ||x_space||) = sqrt(c) * d_geo(O, x), the probe's u_geo."""
    return torch.asinh(curv.sqrt() * L.safe_norm(x))


def hier_score_weight(scores: torch.Tensor, cfg) -> torch.Tensor:
    """s_hat = clip((s - s0) / (1 - s0), 0, 1), or 1 when `use_scores` is off."""
    if not cfg.use_scores:
        return torch.ones_like(scores)
    return ((scores - cfg.s0) / (1.0 - cfg.s0)).clamp(0.0, 1.0)


def hier_eta(s_hat: torch.Tensor, cfg) -> torch.Tensor:
    """eta(s_hat) = eta_hi - (eta_hi - eta_lo) * s_hat, or eta_hi when `eta_mode` is 'const'."""
    if cfg.eta_mode == "const":
        return torch.full_like(s_hat, cfg.eta_hi)
    return cfg.eta_hi - (cfg.eta_hi - cfg.eta_lo) * s_hat


@torch.autocast(device_type=_device_type, enabled=False)
def hier_chain_terms(chain, scores, pair_mask, curv, theta_max_now: float, cfg, aperture_cfg: DictConfig,
                     caption=None) -> dict:
    """
    Per-pair quantities of the hierarchy chain, shared by `hier_chain_loss`
    (training) and `scripts/deep_hierarchy_probe.py hierchain` (offline), so the
    probe can never diverge from what training optimises.

    Args:
        chain: (n_ann, 5, D) Lorentz points [box_text, H1, H2, H3, H4].
        scores: (n_ann, 4) pair scores; pair l is (child=chain[:, l], parent=chain[:, l+1]).
        pair_mask: (n_ann, 4) bool, valid pairs.
        theta_max_now: the current annealed theta_max (same as the base terms).
        caption: (n_ann, D) caption T of each row, or None. When given, adds the
            caption link (child = caption, parent = chain[:, 0] = box text) with
            s_hat = 1 and eta = eta_hi, always valid: keys `cap_*`.

    Only valid pairs are evaluated: they are index-selected first, so an invalid
    (e.g. co-located) pair never enters an angle computation.
    """
    chain = chain.float()
    scores = scores.float()
    curv = curv.float() if torch.is_tensor(curv) else torch.tensor(float(curv), device=chain.device)
    rows, levels = pair_mask.to(chain.device).nonzero(as_tuple=True)
    child = chain[rows, levels]
    parent = chain[rows, levels + 1]

    s_hat = hier_score_weight(scores[rows, levels], cfg)
    eta = hier_eta(s_hat, cfg)
    omega = aperture(parent, curv, aperture_cfg, theta_max_now)   # NOT detached
    xi = L.oxy_angle(parent, child, curv)                         # (parent, child)
    u_parent, u_child = hier_radius(parent, curv), hier_radius(child, curv)

    terms = {
        "n_ann": chain.shape[0], "rows": rows, "levels": levels,
        "s_hat": s_hat, "eta": eta, "omega": omega, "xi": xi,
        "u_parent": u_parent, "u_child": u_child,
        "hinge": torch.clamp(xi - eta * omega, min=0),
        "margin": torch.clamp(u_parent - u_child + cfg.delta, min=0),
        "top": None, "d2": None, "cap_hinge": None, "cap_margin": None,
    }
    if caption is not None:
        box, caption = chain[:, 0], caption.float()
        u_box, u_cap = hier_radius(box, curv), hier_radius(caption, curv)
        terms.update(
            cap_xi=L.oxy_angle(box, caption, curv), cap_omega=aperture(box, curv, aperture_cfg, theta_max_now),
            cap_u_parent=u_box, cap_u_child=u_cap,
        )
        terms["cap_hinge"] = torch.clamp(terms["cap_xi"] - cfg.eta_hi * terms["cap_omega"], min=0)
        terms["cap_margin"] = torch.clamp(u_box - u_cap + cfg.delta, min=0)
    if cfg.top_floor_delta > 0:
        terms["top"] = torch.clamp(aperture_cfg.rho_min + cfg.top_floor_delta - hier_radius(chain[:, 4], curv), min=0)
    if cfg.d2_weight > 0:
        terms["d2"] = L.elementwise_dist(parent, child, curv).square()
    return terms


def reduce_hier_chain_terms(terms: dict, cfg) -> dict:
    """L_chain, L_rad, L_d2 and L_h from `hier_chain_terms`, normalised by n_ann."""
    denom = max(1, terms["n_ann"])
    L_chain = 0.25 * (terms["s_hat"] * terms["hinge"]).sum() / denom
    L_rad = 0.25 * (terms["s_hat"] * terms["margin"]).sum() / denom
    if terms["cap_hinge"] is not None:
        # Caption link: same 1/(4 n_ann) prefactor, s_hat = 1; links 0-3 keep their weights.
        L_chain = L_chain + 0.25 * terms["cap_hinge"].sum() / denom
        L_rad = L_rad + 0.25 * terms["cap_margin"].sum() / denom
    if terms["top"] is not None:
        L_rad = L_rad + terms["top"].sum() / denom
    L_h = cfg.lambda_chain * L_chain + cfg.lambda_rad * L_rad
    L_d2 = None
    if terms["d2"] is not None:
        L_d2 = 0.25 * terms["d2"].sum() / denom
        L_h = L_h + cfg.d2_weight * L_d2
    return {"L_chain": L_chain, "L_rad": L_rad, "L_d2": L_d2, "L_h": L_h}


def hier_chain_loss(chain, scores, pair_mask, curv, theta_max_now: float, cfg, aperture_cfg: DictConfig,
                    caption=None) -> torch.Tensor:
    """
    Score-weighted hierarchy-chain loss (float32), one scalar:

        L_h = lambda_chain * L_chain + lambda_rad * L_rad [+ d2_weight * L_d2]
        L_chain = 1/4 sum_l sum_i v * s_hat * relu(Xi(p, ch) - eta(s_hat) * omega(p)) / n_ann
        L_rad   = 1/4 sum_l sum_i v * s_hat * relu(u(p) - u(ch) + delta) / n_ann  [+ top-floor term]

    With `caption` (hier.caption_link) both also get the link Tbox ⊒ T with
    s_hat = 1, eta = eta_hi. See `hier_chain_terms` for the per-pair quantities.
    """
    return reduce_hier_chain_terms(
        hier_chain_terms(chain, scores, pair_mask, curv, theta_max_now, cfg, aperture_cfg, caption), cfg
    )["L_h"]


@torch.autocast(device_type=_device_type, enabled=False)
def box_text_floor_loss(box_text_feats, curv, cfg, aperture_cfg: DictConfig) -> torch.Tensor:
    """
    Floor guard on every local box text (hier.box_text_floor_delta > 0), annotated or not:

        L_floor = 1/B_loc sum_i relu(rho_min + Delta - u(Tbox_i))
    """
    u = hier_radius(box_text_feats.float(), curv.float())
    return torch.clamp(aperture_cfg.rho_min + cfg.box_text_floor_delta - u, min=0).mean()


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0):
    """
    Computes the HyCoCLIP ReWeight loss.
    """
    
    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    # using hyperbolic distance
    hier_logits_1 = L.elementwise_dist(box_text_feats, hierarchy_feats[0], _curv)
    hier_logits_2 = L.elementwise_dist(hierarchy_feats[0], hierarchy_feats[1], _curv)
    hier_logits_3 = L.elementwise_dist(hierarchy_feats[1], hierarchy_feats[2], _curv)
    hier_logits_4 = L.elementwise_dist(hierarchy_feats[2], hierarchy_feats[3], _curv)

    # mean elementwise distance between the hierarchy entries 
    mean_elementwise_dist = 0.25 * (
        (hier_logits_1**2).mean() +
        (hier_logits_2**2).mean() +
        (hier_logits_3**2).mean() +
        (hier_logits_4**2).mean()
    )

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = (
        0.25*(
            nn.functional.cross_entropy(_scale * image_logits, targets)
            + nn.functional.cross_entropy(_scale * text_logits, targets)
            + nn.functional.cross_entropy(_scale * box_image_logits, targets)
            + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        )
        # hierarchy contrast
        + (0.5 * mean_elementwise_dist)
    )   

    # tried min_radius=0.05 but also didnt include it in hierarchy half apertures
    # might have been a too harsh decrease from 0.1, try 0.75

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    # angle chain between each consecutive element in the hierarchy
    hier_chain_angle_1 = L.oxy_angle(hierarchy_feats[0], box_text_feats, _curv)
    hier_chain_angle_2 = L.oxy_angle(hierarchy_feats[1], hierarchy_feats[0], _curv)
    hier_chain_angle_3 = L.oxy_angle(hierarchy_feats[2], hierarchy_feats[1], _curv)
    hier_chain_angle_4 = L.oxy_angle(hierarchy_feats[3], hierarchy_feats[2], _curv)

    # apertures of hierarchy entries
    hier_aperture_1 = L.half_aperture(hierarchy_feats[0], _curv)
    hier_aperture_2 = L.half_aperture(hierarchy_feats[1], _curv)
    hier_aperture_3 = L.half_aperture(hierarchy_feats[2], _curv)
    hier_aperture_4 = L.half_aperture(hierarchy_feats[3], _curv)

    # Hyperparameters for apertures
    _global_aperture_thresh = 0.7   # inter-modal
    _local_aperture_thresh = 1.2    # intra-modal

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    # Re_Weight: entailment chain using original entailment technique and global aperture threshold
    hier_entailment_loss_1 = torch.clamp(hier_chain_angle_1 - _global_aperture_thresh * hier_aperture_1, min=0).mean()
    hier_entailment_loss_2 = torch.clamp(hier_chain_angle_2 - _global_aperture_thresh * hier_aperture_2, min=0).mean()
    hier_entailment_loss_3 = torch.clamp(hier_chain_angle_3 - _global_aperture_thresh * hier_aperture_3, min=0).mean()
    hier_entailment_loss_4 = torch.clamp(hier_chain_angle_4 - _global_aperture_thresh * hier_aperture_4, min=0).mean()


    entailment_loss = (
        text_image_entailment_loss 
        + box_text_image_entailment_loss 
        + cross_image_entailment_loss 
        + cross_text_entailment_loss

        # Re_Weight: modulating the entailments with the pairwise scores
        + (pairwise_scores[0] * hier_entailment_loss_1).mean()
        + (pairwise_scores[1] * hier_entailment_loss_2).mean()
        + (pairwise_scores[2] * hier_entailment_loss_3).mean()
        + (pairwise_scores[3] * hier_entailment_loss_4).mean()
    )

    # loss = (contrast_weight * contrastive_loss) + (entail_weight * entailment_loss)
    loss = contrastive_loss + (entail_weight * entailment_loss)

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }



@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss_per_sample(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0):
    """
    Computes the HyCoCLIP ReWeight loss.
    """
    
    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    # using hyperbolic distance
    hier_logits_1 = L.elementwise_dist(box_text_feats, hierarchy_feats[0], _curv)
    hier_logits_2 = L.elementwise_dist(hierarchy_feats[0], hierarchy_feats[1], _curv)
    hier_logits_3 = L.elementwise_dist(hierarchy_feats[1], hierarchy_feats[2], _curv)
    hier_logits_4 = L.elementwise_dist(hierarchy_feats[2], hierarchy_feats[3], _curv)

    # mean elementwise distance between the hierarchy entries 
    mean_elementwise_dist = 0.25 * (
        (hier_logits_1**2).mean() +
        (hier_logits_2**2).mean() +
        (hier_logits_3**2).mean() +
        (hier_logits_4**2).mean()
    )

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = (
        0.25*(
            nn.functional.cross_entropy(_scale * image_logits, targets)
            + nn.functional.cross_entropy(_scale * text_logits, targets)
            + nn.functional.cross_entropy(_scale * box_image_logits, targets)
            + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        )
        # hierarchy contrast
        + (0.5 * mean_elementwise_dist)
    )   

    # tried min_radius=0.05 but also didnt include it in hierarchy half apertures
    # might have been a too harsh decrease from 0.1, try 0.75

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    # angle chain between each consecutive element in the hierarchy
    hier_chain_angle_1 = L.oxy_angle(hierarchy_feats[0], box_text_feats, _curv)
    hier_chain_angle_2 = L.oxy_angle(hierarchy_feats[1], hierarchy_feats[0], _curv)
    hier_chain_angle_3 = L.oxy_angle(hierarchy_feats[2], hierarchy_feats[1], _curv)
    hier_chain_angle_4 = L.oxy_angle(hierarchy_feats[3], hierarchy_feats[2], _curv)

    # apertures of hierarchy entries
    hier_aperture_1 = L.half_aperture(hierarchy_feats[0], _curv)
    hier_aperture_2 = L.half_aperture(hierarchy_feats[1], _curv)
    hier_aperture_3 = L.half_aperture(hierarchy_feats[2], _curv)
    hier_aperture_4 = L.half_aperture(hierarchy_feats[3], _curv)

    # Hyperparameters for apertures
    _global_aperture_thresh = 0.7   # inter-modal
    _local_aperture_thresh = 1.2    # intra-modal

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    # Re_Weight: entailment chain using original entailment technique and global aperture threshold
    hier_entailment_loss_1 = torch.clamp(hier_chain_angle_1 - _global_aperture_thresh * hier_aperture_1, min=0)
    hier_entailment_loss_2 = torch.clamp(hier_chain_angle_2 - _global_aperture_thresh * hier_aperture_2, min=0)
    hier_entailment_loss_3 = torch.clamp(hier_chain_angle_3 - _global_aperture_thresh * hier_aperture_3, min=0)
    hier_entailment_loss_4 = torch.clamp(hier_chain_angle_4 - _global_aperture_thresh * hier_aperture_4, min=0)


    entailment_loss = (
        text_image_entailment_loss 
        + box_text_image_entailment_loss 
        + cross_image_entailment_loss 
        + cross_text_entailment_loss

        # Re_Weight: modulating the entailments with the pairwise scores
        + (pairwise_scores[0] * hier_entailment_loss_1).mean()
        + (pairwise_scores[1] * hier_entailment_loss_2).mean()
        + (pairwise_scores[2] * hier_entailment_loss_3).mean()
        + (pairwise_scores[3] * hier_entailment_loss_4).mean()  
    )

    # loss = (contrast_weight * contrastive_loss) + (entail_weight * entailment_loss)
    loss = contrastive_loss + (entail_weight * entailment_loss)

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss_per_sample_repulsion_poly(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0, repulsion_weight=0.1, repulsion_r0=0.5):
    """
    Computes the HyCoCLIP ReWeight loss with polynomial repulsion term.
    Repulsion loss: repulsion_weight * max(0, r0 - r)^2
    where r is the norm of box embeddings and r0 is the target minimum norm (default 0.5).

    When r < r0: penalty increases as r decreases (encourages spreading)
    When r >= r0: no penalty (embeddings are already far enough)
    """
    # Get standard HyCoCLIP ReWeight loss
    base_loss = hyco_reweight_loss_per_sample(image_feats, text_feats, box_image_feats, box_text_feats,
                                   all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores,
                                   _curv, _rank, _scale, entail_weight, contrast_weight)

    # Compute polynomial repulsion loss: max(0, r0 - r)^2
    # r = norm of embeddings
    # The hierarchy embeddings are deliberately left out: in the entailment cones
    # a small norm is what makes a term general, so repelling them would fight
    # the abstraction chain the re-weight loss is trying to build.
    image_norms = torch.norm(image_feats, dim=-1)  # (batch_size,)
    text_norms = torch.norm(text_feats, dim=-1)    # (batch_size,)
    box_image_norms = torch.norm(box_image_feats, dim=-1)  # (batch_size,)
    box_text_norms = torch.norm(box_text_feats, dim=-1)    # (batch_size,)

    # Polynomial repulsion: max(0, r0 - r)^2
    # Only penalize when r < r0 (embeddings are too close together)
    repulsion_image = torch.clamp(repulsion_r0 - image_norms, min=0.0) **2
    repulsion_text = torch.clamp(repulsion_r0 - text_norms, min=0.0) **2
    repulsion_image_box = torch.clamp(repulsion_r0 - box_image_norms, min=0.0) **2
    repulsion_text_box = torch.clamp(repulsion_r0 - box_text_norms, min=0.0) **2
    repulsion_loss = (repulsion_image + repulsion_text + repulsion_image_box + repulsion_text_box).mean()

    # Combine losses
    total_loss = base_loss["loss"] + repulsion_weight * repulsion_loss

    # Update logging with repulsion loss
    logging = base_loss["logging"].copy()
    logging["repulsion_loss"] = repulsion_loss

    return {
        "loss": total_loss,
        "logging": logging,
    }

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss_repulsion_poly(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0, repulsion_weight=0.1, repulsion_r0=0.5):
    """
    Computes the HyCoCLIP ReWeight loss with polynomial repulsion term.
    Repulsion loss: repulsion_weight * max(0, r0 - r)^2
    where r is the norm of box embeddings and r0 is the target minimum norm (default 0.5).

    When r < r0: penalty increases as r decreases (encourages spreading)
    When r >= r0: no penalty (embeddings are already far enough)
    """
    # Get standard HyCoCLIP ReWeight loss
    base_loss = hyco_reweight_loss(image_feats, text_feats, box_image_feats, box_text_feats,
                                   all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores,
                                   _curv, _rank, _scale, entail_weight, contrast_weight)

    # Compute polynomial repulsion loss: max(0, r0 - r)^2
    # r = norm of embeddings
    # The hierarchy embeddings are deliberately left out: in the entailment cones
    # a small norm is what makes a term general, so repelling them would fight
    # the abstraction chain the re-weight loss is trying to build.
    image_norms = torch.norm(image_feats, dim=-1)  # (batch_size,)
    text_norms = torch.norm(text_feats, dim=-1)    # (batch_size,)
    box_image_norms = torch.norm(box_image_feats, dim=-1)  # (batch_size,)
    box_text_norms = torch.norm(box_text_feats, dim=-1)    # (batch_size,)

    # Polynomial repulsion: max(0, r0 - r)^2
    # Only penalize when r < r0 (embeddings are too close together)
    repulsion_image = torch.clamp(repulsion_r0 - image_norms, min=0.0) **2
    repulsion_text = torch.clamp(repulsion_r0 - text_norms, min=0.0) **2
    repulsion_image_box = torch.clamp(repulsion_r0 - box_image_norms, min=0.0) **2
    repulsion_text_box = torch.clamp(repulsion_r0 - box_text_norms, min=0.0) **2
    repulsion_loss = (repulsion_image + repulsion_text + repulsion_image_box + repulsion_text_box).mean()

    # Combine losses
    total_loss = base_loss["loss"] + repulsion_weight * repulsion_loss

    # Update logging with repulsion loss
    logging = base_loss["logging"].copy()
    logging["repulsion_loss"] = repulsion_loss

    return {
        "loss": total_loss,
        "logging": logging,
    }


"""
-----------------------------------------------------------
Added for quick testing on smaller values of K
"""
@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss_slightly_smaller_K(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0):
    """
    Computes the HyCoCLIP ReWeight loss with K = 0.05 instead of 0.1 when calculating the half aperture
    Otherwise it is the same as hyco_reweight_loss
    """

    # instead of the original 0.1, K = 0.09
    smaller_min_radius = 0.09
    
    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    # using hyperbolic distance
    hier_logits_1 = L.elementwise_dist(box_text_feats, hierarchy_feats[0], _curv)
    hier_logits_2 = L.elementwise_dist(hierarchy_feats[0], hierarchy_feats[1], _curv)
    hier_logits_3 = L.elementwise_dist(hierarchy_feats[1], hierarchy_feats[2], _curv)
    hier_logits_4 = L.elementwise_dist(hierarchy_feats[2], hierarchy_feats[3], _curv)

    # mean elementwise distance between the hierarchy entries 
    mean_elementwise_dist = 0.25 * (
        (hier_logits_1**2).mean() +
        (hier_logits_2**2).mean() +
        (hier_logits_3**2).mean() +
        (hier_logits_4**2).mean()
    )

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = (
        0.25*(
            nn.functional.cross_entropy(_scale * image_logits, targets)
            + nn.functional.cross_entropy(_scale * text_logits, targets)
            + nn.functional.cross_entropy(_scale * box_image_logits, targets)
            + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        )
        # hierarchy contrast
        + (0.5 * mean_elementwise_dist)
    )   

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv, min_radius=smaller_min_radius)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv, min_radius=smaller_min_radius)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv, min_radius=smaller_min_radius)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv, min_radius=smaller_min_radius)

    # angle chain between each consecutive element in the hierarchy
    hier_chain_angle_1 = L.oxy_angle(hierarchy_feats[0], box_text_feats, _curv)
    hier_chain_angle_2 = L.oxy_angle(hierarchy_feats[1], hierarchy_feats[0], _curv)
    hier_chain_angle_3 = L.oxy_angle(hierarchy_feats[2], hierarchy_feats[1], _curv)
    hier_chain_angle_4 = L.oxy_angle(hierarchy_feats[3], hierarchy_feats[2], _curv)

    # apertures of hierarchy entries
    hier_aperture_1 = L.half_aperture(hierarchy_feats[0], _curv, min_radius=smaller_min_radius)
    hier_aperture_2 = L.half_aperture(hierarchy_feats[1], _curv, min_radius=smaller_min_radius)
    hier_aperture_3 = L.half_aperture(hierarchy_feats[2], _curv, min_radius=smaller_min_radius)
    hier_aperture_4 = L.half_aperture(hierarchy_feats[3], _curv, min_radius=smaller_min_radius)

    # Hyperparameters for apertures
    _global_aperture_thresh = 0.7   # inter-modal
    _local_aperture_thresh = 1.2    # intra-modal

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    # Re_Weight: entailment chain using original entailment technique and global aperture threshold
    hier_entailment_loss_1 = torch.clamp(hier_chain_angle_1 - _global_aperture_thresh * hier_aperture_1, min=0).mean()
    hier_entailment_loss_2 = torch.clamp(hier_chain_angle_2 - _global_aperture_thresh * hier_aperture_2, min=0).mean()
    hier_entailment_loss_3 = torch.clamp(hier_chain_angle_3 - _global_aperture_thresh * hier_aperture_3, min=0).mean()
    hier_entailment_loss_4 = torch.clamp(hier_chain_angle_4 - _global_aperture_thresh * hier_aperture_4, min=0).mean()


    entailment_loss = (
        text_image_entailment_loss 
        + box_text_image_entailment_loss 
        + cross_image_entailment_loss 
        + cross_text_entailment_loss

        # Re_Weight: modulating the entailments with the pairwise scores
        + (pairwise_scores[0] * hier_entailment_loss_1).mean()
        + (pairwise_scores[1] * hier_entailment_loss_2).mean()
        + (pairwise_scores[2] * hier_entailment_loss_3).mean()
        + (pairwise_scores[3] * hier_entailment_loss_4).mean()
    )

    # loss = (contrast_weight * contrastive_loss) + (entail_weight * entailment_loss)
    loss = contrastive_loss + (entail_weight * entailment_loss)

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def hyco_reweight_loss_very_small_K(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, hierarchy_feats, pairwise_scores, _curv, _rank, _scale, entail_weight=1.0, contrast_weight=1.0):
    """
    Computes the HyCoCLIP ReWeight loss with K = 0.05 instead of 0.1 when calculating the half aperture
    Otherwise it is the same as hyco_reweight_loss
    """

    # instead of the original 0.1, K = 0.09
    smaller_min_radius = 0.075
    
    # Compute logits for contrastive loss.
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    # using hyperbolic distance
    hier_logits_1 = L.elementwise_dist(box_text_feats, hierarchy_feats[0], _curv)
    hier_logits_2 = L.elementwise_dist(hierarchy_feats[0], hierarchy_feats[1], _curv)
    hier_logits_3 = L.elementwise_dist(hierarchy_feats[1], hierarchy_feats[2], _curv)
    hier_logits_4 = L.elementwise_dist(hierarchy_feats[2], hierarchy_feats[3], _curv)

    # mean elementwise distance between the hierarchy entries 
    mean_elementwise_dist = 0.25 * (
        (hier_logits_1**2).mean() +
        (hier_logits_2**2).mean() +
        (hier_logits_3**2).mean() +
        (hier_logits_4**2).mean()
    )

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = (
        0.25*(
            nn.functional.cross_entropy(_scale * image_logits, targets)
            + nn.functional.cross_entropy(_scale * text_logits, targets)
            + nn.functional.cross_entropy(_scale * box_image_logits, targets)
            + nn.functional.cross_entropy(_scale * box_text_logits, targets)
        )
        # hierarchy contrast
        + (0.5 * mean_elementwise_dist)
    )   

    # Hyperbolic entailment loss: text should entail matching image.
    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv, min_radius=smaller_min_radius)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv, min_radius=smaller_min_radius)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv, min_radius=smaller_min_radius)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv, min_radius=smaller_min_radius)

    # angle chain between each consecutive element in the hierarchy
    hier_chain_angle_1 = L.oxy_angle(hierarchy_feats[0], box_text_feats, _curv)
    hier_chain_angle_2 = L.oxy_angle(hierarchy_feats[1], hierarchy_feats[0], _curv)
    hier_chain_angle_3 = L.oxy_angle(hierarchy_feats[2], hierarchy_feats[1], _curv)
    hier_chain_angle_4 = L.oxy_angle(hierarchy_feats[3], hierarchy_feats[2], _curv)

    # apertures of hierarchy entries
    hier_aperture_1 = L.half_aperture(hierarchy_feats[0], _curv, min_radius=smaller_min_radius)
    hier_aperture_2 = L.half_aperture(hierarchy_feats[1], _curv, min_radius=smaller_min_radius)
    hier_aperture_3 = L.half_aperture(hierarchy_feats[2], _curv, min_radius=smaller_min_radius)
    hier_aperture_4 = L.half_aperture(hierarchy_feats[3], _curv, min_radius=smaller_min_radius)

    # Hyperparameters for apertures
    _global_aperture_thresh = 0.7   # inter-modal
    _local_aperture_thresh = 1.2    # intra-modal

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    # Re_Weight: entailment chain using original entailment technique and global aperture threshold
    hier_entailment_loss_1 = torch.clamp(hier_chain_angle_1 - _global_aperture_thresh * hier_aperture_1, min=0).mean()
    hier_entailment_loss_2 = torch.clamp(hier_chain_angle_2 - _global_aperture_thresh * hier_aperture_2, min=0).mean()
    hier_entailment_loss_3 = torch.clamp(hier_chain_angle_3 - _global_aperture_thresh * hier_aperture_3, min=0).mean()
    hier_entailment_loss_4 = torch.clamp(hier_chain_angle_4 - _global_aperture_thresh * hier_aperture_4, min=0).mean()


    entailment_loss = (
        text_image_entailment_loss 
        + box_text_image_entailment_loss 
        + cross_image_entailment_loss 
        + cross_text_entailment_loss

        # Re_Weight: modulating the entailments with the pairwise scores
        + (pairwise_scores[0] * hier_entailment_loss_1).mean()
        + (pairwise_scores[1] * hier_entailment_loss_2).mean()
        + (pairwise_scores[2] * hier_entailment_loss_3).mean()
        + (pairwise_scores[3] * hier_entailment_loss_4).mean()
    )

    # loss = (contrast_weight * contrastive_loss) + (entail_weight * entailment_loss)
    loss = contrastive_loss + (entail_weight * entailment_loss)

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }
"""
Added for quick testing on smaller values of K
-----------------------------------------------------------
"""


@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def accept_the_modality_gap_loss(image_feats, text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0):
    """
    Computes the Accept the Modality Gap loss.
    """
    
    text_logits = -L.pairwise_oxy_angle(text_feats, all_image_feats, _curv)
    image_logits = L.pairwise_oxy_angle(image_feats, all_text_feats, _curv)
    
    targets = get_targets(image_logits.size(0), image_logits.device, _rank)
    
    contrastive_loss = 0.5*(
        nn.functional.cross_entropy(_scale * image_logits, targets) + 
        nn.functional.cross_entropy(_scale * text_logits, targets)
    )
    
    # # Midpoint regularization (absent in the official implementation but described in the paper as part of the proposed method)
    # text_centroid = L.einstein_midpoint(text_feats, _curv)
    # image_centroid = L.einstein_midpoint(image_feats, _curv)
    
    # _sqrt_curv = torch.sqrt(_curv)
    # q, p = 1.1, 1.3 # these values are set arbitrarily, as the official implementation does not specify them nor the paper does
    # # also, according to the paper, this is component-wise
    # text_thr = torch.acosh(torch.clamp(_curv * q, min=1.0+1e-6)) / _sqrt_curv
    # image_thr = torch.acosh(torch.clamp(_curv * p, min=1.0+1e-6)) / _sqrt_curv
    # midpoint_text_reg = torch.sum((text_centroid - text_thr)**2, dim=-1).mean()
    # midpoint_image_reg = torch.sum((image_centroid - image_thr)**2, dim=-1).mean()

    loss = contrastive_loss #+ entail_weight * (midpoint_text_reg + midpoint_image_reg)

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            # "midpoint_text_reg": midpoint_text_reg,
            # "midpoint_image_reg": midpoint_image_reg,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }
    
#### Chord loss, or Death and all its friends

@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def meru_chord_loss(image_feats, text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0):
    """
    Computes the CHOrd loss.
    """
    # Compute logits for contrastive loss.
    image_to_text_logits = -L.pairwise_chord_length(all_text_feats, image_feats, _curv).permute(1,0) # (local_batch_size, global_batch_size) # all_image_feats
    text_to_image_logits = -L.pairwise_chord_length(text_feats, all_image_feats, _curv) # (local_batch_size, global_batch_size) # all_text_feats

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    global_targets = get_targets(text_to_image_logits.size(0), text_to_image_logits.device, _rank)
    
    image_contr_entailment_loss = nn.functional.cross_entropy(_scale * image_to_text_logits, global_targets) # global
    text_contr_entailment_loss = nn.functional.cross_entropy(_scale * text_to_image_logits, global_targets) # global

    contrastive_loss = 0.50 * (
        image_contr_entailment_loss
        + text_contr_entailment_loss
    )

    return {
        "loss": contrastive_loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "image_contr_entailment_loss": image_contr_entailment_loss,
            "text_contr_entailment_loss": text_contr_entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }
    
@torch.autocast(device_type=_device_type, dtype=_cast_dtype, enabled=_enable_autocast)
def chordclip_loss(image_feats, text_feats, box_image_feats, box_text_feats, all_image_feats, all_text_feats, _curv, _rank, _scale, entail_weight=1.0):
    """
    Computes the CHOrd loss.
    """
    # Compute logits for contrastive loss
    image_to_text_logits = -L.safe_pairwise_chord_length(all_text_feats, image_feats, _curv).permute(1,0) # (local_batch_size, global_batch_size) # all_image_feats
    text_to_image_logits = -L.safe_pairwise_chord_length(text_feats, all_image_feats, _curv) # (local_batch_size, global_batch_size) # all_text_feats
    text_to_box_image_logits = -L.safe_pairwise_chord_length(all_text_feats, box_image_feats, _curv).permute(1,0) # (local_batch_size, global_batch_size) # all_text_feats
    box_text_to_image_logits = -L.safe_pairwise_chord_length(box_text_feats, all_image_feats, _curv) # (local_batch_size, global_batch_size) # all_image_feats
    box_text_to_box_image_logits = -L.safe_pairwise_chord_length(box_text_feats, box_image_feats, _curv).permute(1,0) # (local_batch_size, local_batch_size)

    # Compute cross entropy loss: we compute log probabilities and take the
    # diagonal elements as targets: image[i] should match text[i] in batch.
    # Shift the targets according to rank of GPU process (we assume that all
    # GPU processes have the same local batch size).
    global_targets = get_targets(text_to_image_logits.size(0), text_to_image_logits.device, _rank)
    local_targets = get_targets(text_to_image_logits.size(0), text_to_image_logits.device, 0) # rank set to 0 so that targets are in [0, local_batch_size-1]
    
    image_contr_entailment_loss = nn.functional.cross_entropy(_scale * image_to_text_logits, global_targets) # global
    text_contr_entailment_loss = nn.functional.cross_entropy(_scale * text_to_image_logits, global_targets) # global
    text_to_box_image_contr_entailment_loss = nn.functional.cross_entropy(_scale * text_to_box_image_logits, global_targets) # global
    box_text_to_image_contr_entailment_loss = nn.functional.cross_entropy(_scale * box_text_to_image_logits, global_targets) # global
    box_text_to_box_image_contr_entailment_loss = nn.functional.cross_entropy(_scale * box_text_to_box_image_logits, local_targets) # local

    # Compute aperture losses
    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    # Hyperparameters for apertures
    _local_aperture_thresh = 1.2    # intra-modal
    
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()
    
    contrastive_loss = 0.20 * (
        image_contr_entailment_loss
        + text_contr_entailment_loss
        + text_to_box_image_contr_entailment_loss
        + box_text_to_image_contr_entailment_loss
        + box_text_to_box_image_contr_entailment_loss
    )
    
    loss = contrastive_loss + entail_weight * cross_text_entailment_loss
    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "image_contr_entailment_loss": image_contr_entailment_loss,
            "text_contr_entailment_loss": text_contr_entailment_loss,
            "text_to_box_image_contr_entailment_loss": text_to_box_image_contr_entailment_loss,
            "box_text_to_image_contr_entailment_loss": box_text_to_image_contr_entailment_loss,
            "box_text_to_box_image_contr_entailment_loss": box_text_to_box_image_contr_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }