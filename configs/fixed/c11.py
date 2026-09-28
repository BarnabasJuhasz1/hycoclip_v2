"""Arm c11: c4 config (fixed c=1.0, aperture=domain @ 60 deg, rho_min 0.4) + WORKING
batch negatives (fixed Xi, mean over the 16 hardest, omega detached in L_neg). 20k iters."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_C11 as _NEGATIVES

model.curv_init = 1.0
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000
