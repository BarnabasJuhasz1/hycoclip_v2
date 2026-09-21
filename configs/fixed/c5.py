"""Arm c5: fixed curvature c=2.0, aperture=domain @ 30 deg, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN as _APERTURE, NEG_BATCH_30 as _NEGATIVES

model.curv_init = 2.0
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
