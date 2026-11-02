"""Arm c12_floor_norad (A3): c12_hierchain_floor without the radial chain margin.

hier.lambda_rad = 0, so L_h = lambda_chain * L_chain; the box-text floor term is kept."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

hier.lambda_rad = 0.0
