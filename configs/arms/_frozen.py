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


# --------------------------------------------------------------------------
# gamma RE-DERIVED 2026-09-23 with the fixed hycoclip.lorentz.pairwise_oxy_angle.
#
# The bug (introduced in e53700243f9d55868a0579f3829e5d15256e7c90, fixed 2026-09-23):
# pairwise_oxy_angle divided by ||x||^2 where oxy_angle divides by ||x||, so every
# batch-mode Xi was wrong -- ~180 deg at ||x|| < 1, which made the hinge
# relu(aper + gamma - Xi) identically 0 and left the batch-negative term DEAD.
# Every gamma below was originally fit to that broken Xi. Regression test:
# tests/test_lorentz_oxy_angle.py.
#
# BUGGY values, kept so the history is recoverable (same npz, same 25th
# percentile, only the Xi implementation differs):
#   NEG_BATCH_30   0.7638 / 0.4507 / 0.7477
#   NEG_BATCH_60   0.4641 / 0.1761 / 0.3984
#   NEG_BATCH_C7   0.9023 / 0.6744 / 0.9817      NEG_BATCH_C8   0.7682 / 0.5155 / 0.8222
#   NEG_BATCH_C9   1.0602 / 0.7843 / 1.2449      NEG_BATCH_C10  0.9301 / 0.6265 / 1.0865
#   (order: text_image / box_text_image / cross_text)
#
# lambda_neg: every lambda below was gradient-norm-matched through the BROKEN
# Xi and is therefore stale -- recalibrate before reusing any of them.
# --------------------------------------------------------------------------

NEG_BATCH_M6  = _batch(_g(0.4119, -0.0173, 0.2790), 1.4553)   # UNCHANGED: what output/training/m6 actually ran
NEG_BATCH_30  = _batch(_g(0.4687,  0.1666, 0.6263), 2.1180)   # gamma fixed; lambda STALE
NEG_BATCH_60  = _batch(_g(0.3251,  0.0193, 0.3309), 1.5963)   # gamma fixed; lambda STALE
NEG_BATCH_C7  = _batch(_g(0.9301,  0.7717, 0.9527), 1.3999)   # gamma fixed; lambda STALE
NEG_BATCH_C8  = _batch(_g(0.7959,  0.6126, 0.7932), 1.3223)   # gamma fixed; lambda STALE
NEG_BATCH_C9  = _batch(_g(1.0260,  0.8598, 1.0506), 1.1946)   # gamma fixed; lambda STALE
NEG_BATCH_C10 = _batch(_g(0.8956,  0.7017, 0.8920), 1.1386)   # gamma fixed; lambda STALE


# --------------------------------------------------------------------------
# c11 / c12 -- the first arms with a WORKING batch-negative term (fixed Xi):
#   * hard_k=16        mean over the 16 hardest negatives per anchor (of 767)
#   * detach_aperture  omega = aper(p_i) detached inside L_neg only, so the
#                      negative term moves Xi, never the parent's cone
# gamma = 25th percentile of each pair's own off-diagonal slack; lambda_neg =
# 0.5 * lambda_pos(0.2) * median ||grad L_pos|| / ||grad L_neg||, measured
# WITH hard_k/detach (each held-out batch's anchors vs. the pooled 320
# candidates, k scaled to the same hardest fraction as 16 of 767).
# scripts/calibrate_m6.py --theta-max-final 1.0472 --rho-min 0.4 --hard-k 16
#   --detach-aperture --n-batches 20 --batch-size 16 --seed 0 (shard 02050).
#
#  block          cone     source ckpt        curv
#  NEG_BATCH_C11  60 deg   fixed_c4 @20k      1.0    _jobs/calib_c11/
#  NEG_BATCH_C12  60 deg   fixed_c2 @20k      0.5    _jobs/calib_c12/
#  NEG_BATCH_C15  60 deg   c14 @20k           2.0    _jobs/calib_c15/  (alpha-corrected)
# --------------------------------------------------------------------------

def _batch_hard(gamma, lambda_neg):
    return dict(_batch(gamma, lambda_neg), hard_k=16, detach_aperture=True)


NEG_BATCH_C11 = _batch_hard(_g(0.7728, 0.5526, 0.7413), 1.0900)   # grad ratio 10.90 (L_pos 22.22 / L_neg 2.04)
NEG_BATCH_C12 = _batch_hard(_g(0.6682, 0.4577, 0.6419), 0.9015)   # grad ratio  9.01 (L_pos 16.49 / L_neg 1.83)
NEG_BATCH_C15 = _batch_hard(_g(0.7353, 0.2867, 0.6790), 1.5229)   # grad ratio 15.23 (L_pos 30.61 / L_neg 2.01)
