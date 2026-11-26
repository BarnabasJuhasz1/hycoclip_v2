"""Arm c12_hierchain_undetach_noscore_full90k (U1_noscore_90k): U1_90k without HyperHi5 pair scores.

hier.use_scores=False (s_hat = 1 for every valid pair) and hier.eta_mode="const" (eta = eta_hi), as
in c12_hierchain_undetach_noscore; 90k schedule as c12_hierchain_undetach_full90k."""
from .c12_hierchain_undetach_full90k import dataset, hier, model, optim, train

hier.use_scores = False
hier.eta_mode = "const"
