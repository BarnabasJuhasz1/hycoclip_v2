"""Arm c15_hierchain: c15 + score-weighted HyperHi5 hierarchy chain (hier block below).

Base arm c15: c14 config (fixed c=2.0, aperture=domain @ 60 deg, rho_min 0.4, alpha_init
matched to c4's step-0 u_sp -- see c14) + WORKING batch negatives (fixed Xi, mean over
the 16 hardest, omega detached in L_neg), calibrated on c14 @20k. 20k iters."""
import math

from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_C15 as _NEGATIVES

model.curv_init = 2.0
model.learn_curv = False
model.alpha_init = 512**-0.5 * math.sqrt(1.0 / 2.0)

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000

# --- hierarchy chain (HyCoCLIPHierChain); everything above is the base arm, unchanged ---
hier = dict(
    lambda_chain=0.4, lambda_rad=1.0, delta=0.05,
    s0=0.5, eta_hi=1.0, eta_lo=0.6,
    use_scores=True, eta_mode="score", use_proposed=True,
    top_floor_delta=0.0, d2_weight=0.0,
)

dataset.mapper._target_ = "hycoclip.data.webdataset_mapper.HierChainGroundedMapper"
dataset.mapper.use_proposed = "${...hier.use_proposed}"
dataset.mapper.hier_folder = "datasets/train/HyperHi5/v1/json_pairwise"

model._target_ = "hycoclip.models2.HyCoCLIPHierChain"
model.hier = "${..hier}"
