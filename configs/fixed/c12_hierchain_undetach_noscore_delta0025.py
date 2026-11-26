"""Arm c12_hierchain_undetach_noscore_delta0025 (sensitivity): U1_noscore with the radial chain margin hier.delta 0.05 -> 0.025."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

hier.delta = 0.025
