"""Arm m6: aperture=domain@60deg, negatives=batch_m6."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_M6 as _NEGATIVES

model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)
