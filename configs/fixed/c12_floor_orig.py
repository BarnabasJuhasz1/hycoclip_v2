"""Arm c12_floor_orig (A8): c12_hierchain_floor on the `original` HyperHi5 chains.

hier.use_proposed=False (the mapper follows it), so every box is served its `original`
chain and pairwise scores instead of the re-ordered `proposed` one."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

hier.use_proposed = False
