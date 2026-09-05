"""Arm m1: aperture=domain, negatives=none."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN as _APERTURE_DOMAIN, NEG_NONE as _NEG_NONE

model.entailment_cfg = dict(aperture=_APERTURE_DOMAIN, negatives=_NEG_NONE)
