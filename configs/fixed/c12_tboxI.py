"""Arm c12_tboxI: c12 + a fifth positive entailment pair, box text ⊒ full image.

entailment_cfg.pos_box_text_image=True adds 0.5 * mean_i relu(Xi(Tbox_i, I_i) - omega(Tbox_i))
to L_pos (same weight as the other four pairs, no negatives). No hierarchy."""
from .c12 import dataset, model, optim, train

model.entailment_cfg.pos_box_text_image = True
