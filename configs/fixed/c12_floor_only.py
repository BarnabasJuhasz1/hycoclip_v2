"""Arm c12_floor_only (A5): c12_hierchain_floor with the chain and radial terms off.

hier.lambda_chain = hier.lambda_rad = 0, so L_h = 0; the box-text floor term
(box_text_floor_lambda * L_floor) is kept. Same mapper, boxes and chain encoding as floor."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

hier.lambda_chain = 0.0
hier.lambda_rad = 0.0
