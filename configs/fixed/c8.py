"""Arm c8: fixed curvature c=0.5, aperture=domain @ 50 deg, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_50 as _APERTURE, NEG_BATCH_C8 as _NEGATIVES

model.curv_init = 0.5
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
