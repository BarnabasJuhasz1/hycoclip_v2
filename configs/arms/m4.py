"""Arm m4: aperture=domain, negatives=reversed."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN as _APERTURE, NEG_REVERSED as _NEGATIVES

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
