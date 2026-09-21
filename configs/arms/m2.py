"""Arm m2: aperture=meru, negatives=reversed."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_MERU as _APERTURE, NEG_REVERSED as _NEGATIVES

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
