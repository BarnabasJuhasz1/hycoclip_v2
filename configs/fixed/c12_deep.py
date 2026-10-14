"""Arm c12_deep: c12's entailment setup (fixed c=0.5, aperture=domain @ 60 deg, rho_min
0.4, batch negatives NEG_BATCH_C12) on Deep-GRIT (HyperHi5 hierarchies, original chains)
with the deep loss. Negatives cover the 4 base pairs only, with c12's calibration; the
hierarchy pairs get the positive term. 20k iters."""
from ..train_hycoclip_deep_vit_b import dataset, model, optim, train
from ..arms._frozen import APERTURE_DOMAIN_60 as _APERTURE, NEG_BATCH_C12 as _NEGATIVES

model.curv_init = 0.5
model.learn_curv = False

model.loss_fn = "hycoclip_deep_cfg_loss"
model.entailment_cfg = dict(aperture=_APERTURE, negatives=_NEGATIVES)

train.num_iterations = 20000
