"""Arm c12_floor_noscore (A6): c12_hierchain_floor without HyperHi5 pair scores.

hier.use_scores=False (s_hat = 1 for every valid pair) and hier.eta_mode="const"
(eta = eta_hi = 1.0). Everything else as floor."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

hier.use_scores = False
hier.eta_mode = "const"
