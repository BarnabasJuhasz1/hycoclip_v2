"""Arm m4: aperture=domain, negatives=reversed."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN as _APERTURE_DOMAIN, NEG_REVERSED as _NEG_REVERSED

model.entailment_cfg = dict(aperture=_APERTURE_DOMAIN, negatives=_NEG_REVERSED)
