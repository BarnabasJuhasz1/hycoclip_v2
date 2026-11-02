"""Arm c12_floor_theta90: c12_hierchain_floor with theta_max = pi/2 for the whole run.

theta_max_final = pi/2, so the anneal (pi/2 -> theta_max_final) is constant: the domain
aperture is asin(rho_min / rho) from step 0 to the end. Everything else as floor."""
import math

from .c12_hierchain_floor import dataset, hier, model, optim, train

model.entailment_cfg.aperture.theta_max_final = math.pi / 2
