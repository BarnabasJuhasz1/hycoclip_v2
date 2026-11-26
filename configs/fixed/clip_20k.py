"""Arm clip_20k: the CLIP baseline (configs/train_clip_vit_b.py) on a full 20k schedule. The original
clip run used num_iterations=90000, so its 20k checkpoint sits mid-cosine."""
from ..train_clip_vit_b import dataset, model, optim, train

train.num_iterations = 20000
