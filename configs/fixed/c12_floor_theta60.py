"""Arm c12_floor_theta60 (T60): c12_hierchain_floor with theta_max = 60 deg for the whole run.

theta_max_warmup_frac = 0: losses.theta_max_at returns theta_max_final (1.0472, as floor)
from iteration 1, the first training step, so there is no pi/2 -> 60 deg anneal."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

model.entailment_cfg.aperture.theta_max_warmup_frac = 0.0
