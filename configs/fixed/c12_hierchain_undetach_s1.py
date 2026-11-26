"""Arm c12_hierchain_undetach_s1 (U1_s1): c12_hierchain_undetach with train.seed=1."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

train.seed = 1
