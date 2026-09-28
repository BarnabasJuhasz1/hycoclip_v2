"""Arm c16: c12 config (fixed c=0.5, aperture=domain @ 60 deg, rho_min 0.4, default
alpha) with negatives OFF -- the no-negatives control for c12. 20k iters."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_NONE as _NEGATIVES

model.curv_init = 0.5
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000
