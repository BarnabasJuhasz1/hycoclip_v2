"""Arm c12_s1: c12 with train.seed=1 (model init and data order)."""
from .c12 import dataset, model, optim, train

train.seed = 1
