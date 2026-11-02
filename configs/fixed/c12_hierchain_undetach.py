"""Arm c12_hierchain_undetach (U1): c12_hierchain (no floor term) with omega NOT detached in L_neg.

negatives.detach_aperture=False: the batch negative term's slack Xi(p_i, ch_j) - aper(p_i)
keeps the gradient through aper(p_i), so negatives can also shrink the parent's cone by
pushing p_i outward. gamma / lambda_neg stay NEG_BATCH_C12's (calibrated with detach)."""
from .c12_hierchain import dataset, hier, model, optim, train

model.entailment_cfg.negatives.detach_aperture = False
