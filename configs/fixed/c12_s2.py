"""Arm c12_s2: c12 with train.seed=2 (model init and data order)."""
from .c12 import dataset, model, optim, train

train.seed = 2
