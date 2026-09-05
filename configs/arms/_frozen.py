"""
Shared, frozen entailment building blocks for the m0-m5 ablation arms
(configs/arms/m{0..5}.py). Each arm sets ONLY

    model.entailment_cfg = dict(aperture=<one of the APERTURE_* below>,
                                 negatives=<one of the NEG_* below>)

after importing dataset/model/optim/train unchanged from
configs/train_hycoclip_vit_b.py (M0's actual training config). Two arms
sharing a negatives mode (m2/m4 = reversed, m3/m5 = batch) both read their
dict from the SAME lines below, so "identical gamma and lambda_neg across
arms using the same mode" holds by construction -- edit gamma/lambda_neg
here once, not per arm.

Only the fields that vary per aperture mode are present (min_radius for
meru; rho_min/theta_max_final/theta_max_warmup_frac for domain) -- eps,
global_thresh, and local_thresh are NOT config fields: they are plain
Python constants in hycoclip.losses (MERU_HALF_APERTURE_EPS,
MERU_GLOBAL_THRESH, MERU_LOCAL_THRESH), read directly by the code, never
part of this ablation's design. See hycoclip.losses.entailment_cfg_field_usage
and hycoclip.models2.MERU.__init__'s startup log for which fields a given
run actually reads. entailment_cfg is used AS-IS (never merged with
hycoclip.losses.DEFAULT_ENTAILMENT_CFG), so a dict here must be complete for
its own mode and nothing else -- flipping .aperture.mode on one of these
without also swapping in the matching APERTURE_* raises immediately on the
first missing field (scripts/test_domain_aperture.py::
test_mode_flip_without_fields_raises).

--------------------------------------------------------------------------
Calibration provenance (gamma, lambda_neg):

  scripts/calibrate.py --checkpoint-path .../hycoclip_vanila/checkpoint_00030000.pth
      --n-batches 50 --batch-size 16 --fixed-gamma 0.1
      (run with OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 -- see calibrate.py's
      docstring / the session notes on this sandbox's CPU-time ulimit)

  gamma = 0.1 for BOTH modes: FIXED, not calibrated. The percentile rule
  (gamma at which 20/25/30% of negatives are active, pooled slack
  distribution) was attempted and is ill-conditioned on M0 -- apertures are
  saturated near pi/2 and radii are largely equal, collapsing the slack
  distribution to a spike near zero. At N=50 (up from the N=4 batches this
  was first tried on) the percentile curve is much better-behaved and no
  longer strictly negative, but gamma=0.1 still lands close to the 30% mark,
  not 20-25%:
    reversed: 20% -> gamma=-0.0593, 25% -> gamma=-0.0007, 30% -> gamma=0.0894
    batch:    20% -> gamma=-0.1474, 25% -> gamma=0.0008,  30% -> gamma=0.1270
  gamma=0.1 is a chosen fixed margin, not the percentile rule's answer.

  lambda_neg: measured directly on the M0 checkpoint (not "at init" -- every
  attempt at init gave ~0% active negatives regardless of gamma, tripping
  calibrate.py's <1%-active fallback every time, so init was skipped this
  round per instruction) at gamma=0.1, lambda_pos=0.2 (= model.entail_weight):
    reversed: ||grad L_pos||=1.49056  ||grad L_neg||=4.87699
              active_frac=28.12%  lambda_neg=0.061126230082634646
    batch:    ||grad L_pos||=1.49056  ||grad L_neg||=3.67719
              active_frac=28.54%  lambda_neg=0.08107055231456024
  calibrated_at: 2026-09-05T18:12:49 (reversed) / 2026-09-05T18:12:52 (batch)
  Full percentile tables, IQR, and histograms:
    .../hycoclip_vanila/calibration/  (N=50, the run these numbers are from)
    .../hycoclip_vanila/calibration/small_run_n4_for_comparison/  (N=4, kept
      for comparison -- lambda_neg moved appreciably between N=4 and N=50,
      see that run's own YAML for its numbers)
--------------------------------------------------------------------------
"""

APERTURE_MERU = dict(mode="meru", min_radius=0.1)
APERTURE_DOMAIN = dict(
    mode="domain",
    rho_min=0.4,
    theta_max_final=0.5235987755982988,
    theta_max_warmup_frac=0.15,
)

NEG_NONE = dict(mode="none")
NEG_REVERSED = dict(
    mode="reversed",
    gamma=0.1,
    lambda_neg=0.061126230082634646,
    lambda_neg_warmup_frac=0.05,
)
NEG_BATCH = dict(
    mode="batch",
    gamma=0.1,
    lambda_neg=0.08107055231456024,
    lambda_neg_warmup_frac=0.05,
    batch_mask_sim_threshold=None,
    batch_subsample_m=None,
)
