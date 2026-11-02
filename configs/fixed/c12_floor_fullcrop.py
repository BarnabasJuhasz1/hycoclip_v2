"""Arm c12_floor_fullcrop: c12_hierchain_floor + no box_image ⊒ full_image hinge for near-full crops.

entailment_cfg.full_crop_threshold=0.9: rows whose drawn box covers >= 90% of the image
(box_area_ratio, from the GRIT box coordinates, served by mapper.box_area_folder) get a 0
cross_image positive hinge; the mean still divides by B_loc. All other terms unchanged."""
from .c12_hierchain_floor import dataset, hier, model, optim, train

model.entailment_cfg.full_crop_threshold = 0.9
dataset.mapper.box_area_folder = "datasets/train/GRIT/box_area"
