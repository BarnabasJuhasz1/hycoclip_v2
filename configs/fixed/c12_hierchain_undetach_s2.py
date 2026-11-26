"""Arm c12_hierchain_undetach_s2 (U1_s2): c12_hierchain_undetach with train.seed=2."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

train.seed = 2
