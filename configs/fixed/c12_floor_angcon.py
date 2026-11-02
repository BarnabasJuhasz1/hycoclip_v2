"""Arm c12_floor_angcon: c12_hierchain_floor with angle-based contrastive logits.

model.contrastive_logits="spatial_cosine": the four contrastive logit matrices are the cosine of
the spatial components times the learned logit scale, instead of -d_L. Entailment, negatives and
hierarchy terms unchanged."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

model.contrastive_logits = "spatial_cosine"
