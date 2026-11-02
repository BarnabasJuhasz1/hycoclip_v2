"""Arm c12_floor_learncurv: c12_hierchain_floor with learnable curvature.

learn_curv=True, init c0 = 0.5 as in c12, clamped to [c0/10, 10 c0] (MERU's existing clamp)."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

model.learn_curv = True
