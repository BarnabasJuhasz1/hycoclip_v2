"""Arm m2: aperture=meru, negatives=reversed."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_MERU as _APERTURE_MERU, NEG_REVERSED as _NEG_REVERSED

model.entailment_cfg = dict(aperture=_APERTURE_MERU, negatives=_NEG_REVERSED)
