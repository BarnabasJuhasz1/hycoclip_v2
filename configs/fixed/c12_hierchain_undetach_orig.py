"""Arm c12_hierchain_undetach_orig (U1_orig): U1 on the original HyperHi5 chains.

hier.use_proposed=False; the mapper follows through ${...hier.use_proposed}, as in c12_floor_orig."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

hier.use_proposed = False
