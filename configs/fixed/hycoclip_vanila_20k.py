"""Arm hycoclip_vanila_20k: the hycoclip_vanila baseline (configs/train_hycoclip_vit_b.py: HyCoCLIP,
learned curvature from 1.0, default meru-mode entailment) on a full 20k schedule. The original
hycoclip_vanila run used num_iterations=90000, so its 20k checkpoint sits mid-cosine."""
from ..train_hycoclip_vit_b import dataset, model, optim, train

train.num_iterations = 20000
