#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
The single source of truth for every geometric constant the G2-G8 report
modules quote (saturation edges, aperture ceilings, gradient bounds, the
effective-K comparison to meru mode). Every threshold, assertion, and figure
annotation anywhere in `geometry_report/` must read its number from
`predict()` -- no literal geometric constant (a rho_min, a theta_max, a
ceiling angle, ...) should appear hardcoded anywhere else in this package.
Numbers particular to one arm (rho_min=0.4, theta_max_final=pi/6, ...) live
in that arm's config; `predict()` is what turns a config + a curvature into
the geometry that config implies.

All formulas here mirror real call sites exactly (`hycoclip.lorentz.half_aperture`,
`hycoclip.losses.aperture`, `hycoclip.losses.enforce_domain`,
`hycoclip.losses.k_eff`) -- see the comment above each field for the exact
line it's derived from. `losses.k_eff` itself is called directly rather than
re-derived, so there is no way for `K_eff` here to silently drift from what
`hycoclip.diagnostics`/`scripts/calibrate.py` already compute.

## Why the domain-mode aperture ceiling is NOT theta_max

`enforce_domain` (`hycoclip/losses.py::enforce_domain`) floors the TANGENT
norm, i.e. `sqrt(c)*d_geo`, at `rho_min`:

    sqrt(c) * d_geo  >=  rho_min

But `aperture()`'s domain branch consumes `rho = sqrt(c)*rho_sp` -- the
SPATIAL norm, taken after `exp_map0` -- and the two are related by
`sqrt(c)*rho_sp = sinh(sqrt(c)*d_geo)` (see docs/CONVENTIONS.md). Since
`sinh(x) > x` for `x > 0`, the realized floor on `sqrt(c)*rho_sp` is
`sinh(rho_min)`, strictly larger than `rho_min` itself. `aperture()`'s own
`arg = sin(theta_max) * rho_min / rho` therefore never reaches its naively
expected maximum `sin(theta_max)` (which would need `rho == rho_min`) --
its real maximum is `sin(theta_max) * rho_min / sinh(rho_min) < sin(theta_max)`,
so the realized aperture ceiling `asin(...)` sits strictly below `theta_max`.

Concretely, at `rho_min=0.4`, `theta_max=pi/6` (30 deg): `sinh(0.4) =
0.41075...`, `arcsin_arg_max = sin(pi/6)*0.4/0.41075 = 0.48691...`,
`aperture_ceiling = asin(0.48691) = 0.5085 rad = 29.14 deg`, not 30 deg.
This gap grows with `rho_min` (`rho_min/sinh(rho_min) -> 0` as `rho_min ->
inf`; it's `1` only in the `rho_min -> 0` limit).
"""
from __future__ import annotations

import math

from hycoclip import losses


def predict(entailment_cfg, curv, theta_max: float | None = None) -> dict:
    """
    Args:
        entailment_cfg: the model's full entailment config (`model.entailment_cfg`
            -- has `.aperture.mode` etc.), same object every other geometry-
            reading call site in this repo (`losses.aperture`, `extract_embeddings.py`,
            `hycoclip.diagnostics`) already takes.
        curv: current curvature (a plain float/Tensor scalar, e.g.
            `model.curv.exp().item()`). Every quantity below is expressed in
            the `sqrt(c)`-scaled convention (`sqrt(c)*d_geo`, `sqrt(c)*rho_sp`)
            established in docs/CONVENTIONS.md, so `curv` does not actually
            appear in any formula below -- it's accepted for interface
            symmetry with every other geometry call site (and so a future
            quantity that DOES need it doesn't require a signature change),
            not because today's constants are curvature-dependent.
        theta_max: only meaningful in "domain" mode. Domain mode's aperture
            angle is annealed over training (`losses.theta_max_at`), so unlike
            every other field of `entailment_cfg` this one has no single
            static value -- pass the value for the training step you want to
            predict (e.g. `losses.theta_max_at(step, total_steps, cfg.aperture)`).
            Defaults to `cfg.aperture.theta_max_final`, i.e. the fully-annealed,
            steady-state operating point, when omitted. Unused in "meru" mode
            (meru's raw/unscaled half-aperture ceiling is theta_max-independent;
            see the "meru" branch below).

    Returns a dict; see the module docstring for the "why" of the domain-mode
    formulas.
    """
    mode = entailment_cfg.aperture.mode

    if mode == "meru":
        # L.half_aperture's own formula (hycoclip/lorentz.py):
        #   asin_input = 2 * min_radius / (sqrt(c)*rho_sp + eps)
        # saturates to 1 (half_aperture == pi/2) exactly when
        # sqrt(c)*rho_sp == 2*min_radius. The "2" and the "pi/2" here are
        # L.half_aperture's own literal formula/asin range, not
        # experiment-specific numbers.
        K = float(entailment_cfg.aperture.min_radius)
        return {
            "mode": "meru",
            "K": K,
            "saturation_edge_rho_sp": 2.0 * K,
            "aperture_ceiling": math.pi / 2,
            "grad_bound_rho": float("inf"),
            "floor_d_geo": None,
        }

    elif mode == "domain":
        cfg = entailment_cfg.aperture
        rho_min = float(cfg.rho_min)
        tm = float(theta_max) if theta_max is not None else float(cfg.theta_max_final)
        s = math.sin(tm)

        # enforce_domain floors sqrt(c)*d_geo at rho_min exactly (its own
        # formula: ||x_new|| = ||x_orig|| + rho_min/sqrt(c), minimized at
        # ||x_orig||=0). floor_rho_sp is that floor's image under
        # rho_sp = sinh(sqrt(c)*d_geo)/sqrt(c), i.e. the smallest
        # sqrt(c)*rho_sp any post-enforce_domain, post-exp_map0 embedding
        # can realize.
        floor_d_geo = rho_min
        floor_rho_sp = math.sinh(rho_min)

        # aperture()'s domain branch: arg = sin(theta_max) * rho_min / rho,
        # rho = sqrt(c)*rho_sp (hycoclip/losses.py::aperture). arg is
        # maximized at the smallest realizable rho, i.e. rho = floor_rho_sp.
        arcsin_arg_max = s * rho_min / floor_rho_sp
        aperture_ceiling = math.asin(arcsin_arg_max)

        # Gap between the naively-expected saturation argument (sin(theta_max),
        # which would be reached only if the floor were rho_min itself rather
        # than sinh(rho_min)) and the realized one -- see module docstring.
        # Positive for every rho_min > 0 since sinh(rho_min) > rho_min there,
        # i.e. this IS the "aperture()'s own domain-branch clamp never
        # triggers for real, non-degenerate data" guarantee, quantified.
        clamp_margin = s - arcsin_arg_max

        # d(asin(s*rho_min/rho))/d(rho) = -(s*rho_min/rho^2) / sqrt(1-arg^2);
        # magnitude is maximized at the smallest realizable rho (floor_rho_sp),
        # where it simplifies (using arg_max = s*rho_min/floor_rho_sp, so
        # s*rho_min = arg_max*floor_rho_sp = arg_max*sinh(rho_min)) to
        # arg_max / (sinh(rho_min) * sqrt(1-arg_max^2)). tan(theta_max)/rho_min
        # is the requested (looser, closed-form, theta_max-only) bound on
        # that quantity.
        grad_bound_rho = math.tan(tm) / rho_min

        # Exactly hycoclip.losses.k_eff -- delegated, not re-derived, so this
        # can never silently drift from what hycoclip.diagnostics and
        # scripts/calibrate.py already compute for the meru-vs-domain K
        # comparison.
        K_eff = losses.k_eff(cfg, tm)

        return {
            "mode": "domain",
            "theta_max": tm,
            "floor_d_geo": floor_d_geo,
            "floor_rho_sp": floor_rho_sp,
            "arcsin_arg_max": arcsin_arg_max,
            "aperture_ceiling": aperture_ceiling,
            "clamp_margin": clamp_margin,
            "grad_bound_rho": grad_bound_rho,
            "K_eff": K_eff,
        }

    else:
        raise ValueError(f"Unknown aperture cfg.mode: {mode!r}")
