"""Arm c2: fixed curvature c=0.5, aperture=domain @ 60 deg, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_60 as _NEGATIVES

model.curv_init = 0.5
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
