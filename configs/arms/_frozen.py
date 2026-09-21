"""Shared entailment building blocks for the m* and fixed/c* arms.

Each arm sets only `model.entailment_cfg = dict(aperture=..., negatives=...)`.
entailment_cfg is used AS-IS (never merged with DEFAULT_ENTAILMENT_CFG), so a
dict here must be complete for its own aperture.mode and nothing else.

gamma may be a scalar or a per-pair mapping; a None entry disables that pair
type's negative term (hycoclip.losses.resolve_pair_gamma).

Calibration provenance -- scripts/calibrate_m6.py, 20x bs16 held-out, shard
02050. gamma[pair] = 25th percentile of that pair's own off-diagonal batch
slack; lambda_neg = 0.5 * lambda_pos(0.2) * median grad-norm ratio. JSON +
histograms live next to each source checkpoint.

  block          cone     source ckpt        curv
  NEG_BATCH      meru     M0 @30k            learned   gamma=0.1 fixed, not calibrated
  NEG_REVERSED   meru     M0 @30k            learned   gamma=0.1 fixed, not calibrated
  NEG_BATCH_M6   60 deg   M1 @20k            0.10      superseded -- see below
  NEG_BATCH_30   30 deg   m5 @20k            0.10
  NEG_BATCH_60   60 deg   m6 final           0.10      corrects M6's box_text_image
  NEG_BATCH_C7   40 deg   fixed_c2 @20k      0.5
  NEG_BATCH_C8   50 deg   fixed_c2 @20k      0.5
  NEG_BATCH_C9   40 deg   fixed_c4 @20k      1.0
  NEG_BATCH_C10  50 deg   fixed_c4 @20k      1.0

NEG_BATCH_M6 is kept unedited because output/training/m6 was trained with it;
it is wrong going forward (box_text_image -0.0173 should be +0.1859, which
left all four negative terms at ~0 from iter 3000 on). Use NEG_BATCH_60.

C7-C10 are calibrated at their own curvature. NEG_BATCH_30/60 are not (no
checkpoint existed at the target c), so they are a starting margin: log the
active-hinge fraction per pair type and re-calibrate if a live pair falls
below 0.5%.
"""

APERTURE_MERU      = dict(mode="meru", min_radius=0.1)
# theta_max_final in radians; K_eff = 0.5*rho_min*sin(theta_max_final).
APERTURE_DOMAIN    = dict(mode="domain", rho_min=0.4, theta_max_final=0.524,  theta_max_warmup_frac=0.15)  # 30 deg, K_eff 0.100
APERTURE_DOMAIN_40 = dict(mode="domain", rho_min=0.4, theta_max_final=0.6981, theta_max_warmup_frac=0.15)  # 40 deg, K_eff 0.129
APERTURE_DOMAIN_50 = dict(mode="domain", rho_min=0.4, theta_max_final=0.8727, theta_max_warmup_frac=0.15)  # 50 deg, K_eff 0.153
APERTURE_DOMAIN_60 = dict(mode="domain", rho_min=0.4, theta_max_final=1.0472, theta_max_warmup_frac=0.15)  # 60 deg, K_eff 0.173

NEG_NONE = dict(mode="none")

NEG_REVERSED = dict(mode="reversed", gamma=0.1, lambda_neg=0.061, lambda_neg_warmup_frac=0.05)

NEG_BATCH = dict(mode="batch", gamma=0.1, lambda_neg=0.081, lambda_neg_warmup_frac=0.05,
                 batch_mask_sim_threshold=None, batch_subsample_m=None)


def _batch(gamma, lambda_neg):
    return dict(mode="batch", gamma=gamma, lambda_neg=lambda_neg, lambda_neg_warmup_frac=0.10,
                batch_mask_sim_threshold=None, batch_subsample_m=None)


def _g(text_image, box_text_image, cross_text):
    # cross_image is always disabled: Xi ~= 85-93 deg, arcsin caps aper at 90,
    # and box_image ~= full_image in GRIT -- never containable at any gamma.
    return dict(text_image=text_image, box_text_image=box_text_image,
                cross_text=cross_text, cross_image=None)


NEG_BATCH_M6  = _batch(_g(0.4119, -0.0173, 0.2790), 1.4553)
NEG_BATCH_30  = _batch(_g(0.7603,  0.4494, 0.7464), 2.1180)
NEG_BATCH_60  = _batch(_g(0.4692,  0.1859, 0.4085), 1.5963)
NEG_BATCH_C7  = _batch(_g(0.8962,  0.6698, 0.9840), 1.3999)
NEG_BATCH_C8  = _batch(_g(0.7617,  0.5108, 0.8250), 1.3223)
NEG_BATCH_C9  = _batch(_g(1.0528,  0.7895, 1.2470), 1.1946)
NEG_BATCH_C10 = _batch(_g(0.9219,  0.6323, 1.0884), 1.1386)
