"""Arm c12_hierchain_undetach_noscore_lrad3 (sensitivity): U1_noscore with hier.lambda_rad 1.0 -> 3.0."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

hier.lambda_rad = 3.0
