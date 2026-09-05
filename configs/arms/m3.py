"""Arm m3: aperture=meru, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_MERU as _APERTURE_MERU, NEG_BATCH as _NEG_BATCH

model.entailment_cfg = dict(aperture=_APERTURE_MERU, negatives=_NEG_BATCH)
