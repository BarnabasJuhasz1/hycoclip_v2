"""Arm m0: aperture=meru, negatives=none."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_MERU as _APERTURE, NEG_NONE as _NEGATIVES

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
