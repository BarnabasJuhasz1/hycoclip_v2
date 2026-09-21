"""Plain HyCoCLIP (meru aperture, negatives=none) with curvature fixed at c=1.0."""
from ..train_hycoclip_vit_b import dataset, model, optim, train

model.curv_init = 1.0
model.learn_curv = False
