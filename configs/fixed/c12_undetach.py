"""Arm c12_undetach: c12 (no hierarchy) with omega NOT detached in L_neg. Control for U1.

negatives.detach_aperture=False, as in c12_hierchain_undetach; gamma / lambda_neg stay
NEG_BATCH_C12's (calibrated with detach)."""
from .c12 import dataset, model, optim, train

model.entailment_cfg.negatives.detach_aperture = False
