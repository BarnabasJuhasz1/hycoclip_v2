"""Arm c12_hierchain_undetach_noscore_lchain08 (sensitivity): U1_noscore with hier.lambda_chain 0.4 -> 0.8."""
from .c12_hierchain_undetach_noscore import dataset, hier, model, optim, train

hier.lambda_chain = 0.8
