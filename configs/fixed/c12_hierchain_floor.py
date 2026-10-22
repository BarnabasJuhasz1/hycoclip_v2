"""Arm c12_hierchain_floor: c12_hierchain + floor guard on every local box text.

loss += box_text_floor_lambda * mean_i relu(rho_min + Delta - u(Tbox_i)) over all
B_loc box texts, annotated or not (see losses.box_text_floor_loss). delta drops
to 0.025 so four levels at 0.025 fit below box text at rho_min + 0.1."""
from .c12_hierchain import dataset, hier, model, optim, train

hier.box_text_floor_delta = 0.1
hier.box_text_floor_lambda = 2.0
hier.delta = 0.025
