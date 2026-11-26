"""Arm c12_hierchain_undetach_noscore_delta01 (sensitivity): U1_noscore with the radial chain margin hier.delta 0.05 -> 0.1."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

hier.delta = 0.1
