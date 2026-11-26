"""Arm c12_hierchain_undetach_noscore (U1_noscore): U1 without HyperHi5 pair scores.

hier.use_scores=False (s_hat = 1 for every valid pair) and hier.eta_mode="const"
(eta = eta_hi = 1.0), as in c12_floor_noscore."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

hier.use_scores = False
hier.eta_mode = "const"
