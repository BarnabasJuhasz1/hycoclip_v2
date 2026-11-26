"""Arm c12_hierchain_undetach_noscore_s1 (U1_noscore_s1): c12_hierchain_undetach_noscore with train.seed=1."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

train.seed = 1
