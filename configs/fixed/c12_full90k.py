"""Arm c12_full90k: c12 trained from scratch on a 90k schedule.

Only num_iterations changes, so the LR schedule is the one clip_90k / hycoclip_vanila_90k used
(4000 warmup steps, cosine to 0 at 90k). The aperture / lambda_neg warmups are fractions of
num_iterations and scale with it. Not the existing output/training/c12_90k, which continued c12
from 20k with a 500-step re-warm to 0.5x LR."""
from .c12 import dataset, model, optim, train

train.num_iterations = 90000
