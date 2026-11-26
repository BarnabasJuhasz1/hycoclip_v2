"""Arm c12_hierchain_undetach_noscore_s2 (U1_noscore_s2): c12_hierchain_undetach_noscore with train.seed=2."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

train.seed = 2
