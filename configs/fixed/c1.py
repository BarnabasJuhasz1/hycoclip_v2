"""Arm c1: fixed curvature c=0.5, aperture=domain @ 30 deg, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN as _APERTURE, NEG_BATCH_30 as _NEGATIVES

model.curv_init = 0.5
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
