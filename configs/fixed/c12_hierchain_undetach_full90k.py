"""Arm c12_hierchain_undetach_full90k (U1_90k): U1 trained from scratch on a 90k schedule.

Only num_iterations changes (4000 warmup steps, cosine to 0 at 90k, as for clip_90k /
hycoclip_vanila_90k); the aperture / lambda_neg warmups are fractions of num_iterations."""
from .c12_hierchain_undetach import dataset, hier, model, optim, train

train.num_iterations = 90000
