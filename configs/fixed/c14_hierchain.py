"""Arm c14_hierchain: c14 + score-weighted HyperHi5 hierarchy chain (hier block below).

Base arm c14: fixed c=2.0, aperture=domain @ 60 deg, rho_min 0.4, negatives OFF, with
alpha_init matched so the step-0 u_sp distribution equals c4's (c=1.0). 20k iters.

At step 0, u_sp = sinh(sqrt(c) * alpha * ||raw|| + rho_min) (enforce_domain, then
exp_map0), with ||raw|| identical across arms (same seed, same init). Holding
sqrt(c) * alpha fixed at c4's 1.0 * 512**-0.5 therefore reproduces c4's step-0 u_sp
EXACTLY, per sample (so also the median): alpha = 512**-0.5 / sqrt(2) = 1/32.
At the default alpha, a c=2.0 arm starts at u_sp ~ 2.7 (c5/c6)."""
import math

from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_NONE as _NEGATIVES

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
