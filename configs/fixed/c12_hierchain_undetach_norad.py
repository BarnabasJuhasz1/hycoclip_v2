"""Arm c12_hierchain_undetach_norad (U1_norad): U1 with lambda_rad=0, as in c12_floor_norad."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

hier.lambda_rad = 0.0
