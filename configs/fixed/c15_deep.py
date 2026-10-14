"""Arm c15_deep: c15's entailment setup (fixed c=2.0, aperture=domain @ 60 deg, rho_min
0.4, alpha_init matched -- see c14, batch negatives NEG_BATCH_C15) on Deep-GRIT (HyperHi5
hierarchies, original chains) with the deep loss. Negatives cover the 4 base pairs only,
with c15's calibration; the hierarchy pairs get the positive term. 20k iters."""
import math

from ..train_hycoclip_deep_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_C15 as _NEGATIVES

model.curv_init = 2.0
model.learn_curv = False
model.alpha_init = 512**-0.5 * math.sqrt(1.0 / 2.0)

model.loss_fn = "hycoclip_deep_cfg_loss"
model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000
