"""Arm c9: fixed curvature c=1.0, aperture=domain @ 40 deg, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_40 as _APERTURE, NEG_BATCH_C9 as _NEGATIVES

model.curv_init = 1.0
model.learn_curv = False

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
