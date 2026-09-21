"""Arm m1: aperture=domain, negatives=none."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN as _APERTURE, NEG_NONE as _NEGATIVES

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
