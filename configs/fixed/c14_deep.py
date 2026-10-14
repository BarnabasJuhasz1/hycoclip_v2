"""Arm c14_deep: c14's entailment setup (fixed c=2.0, aperture=domain @ 60 deg, rho_min
0.4, negatives OFF, alpha_init matched to c4's step-0 u_sp -- see c14) on Deep-GRIT
(HyperHi5 hierarchies, original chains) with the deep loss. 20k iters."""
import math

from ..train_hycoclip_deep_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_NONE as _NEGATIVES

model.curv_init = 2.0
model.learn_curv = False
model.alpha_init = 512**-0.5 * math.sqrt(1.0 / 2.0)

model.loss_fn = "hycoclip_deep_cfg_loss"
model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000
