"""Arm m5: aperture=domain, negatives=batch."""
from ..train_hycoclip_vit_b import dataset, model, optim, train
from ._frozen import APERTURE_DOMAIN as _APERTURE_DOMAIN, NEG_BATCH as _NEG_BATCH

model.entailment_cfg = dict(aperture=_APERTURE_DOMAIN, negatives=_NEG_BATCH)
