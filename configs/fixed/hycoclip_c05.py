"""Plain HyCoCLIP (meru aperture, negatives=none) with curvature fixed at c=0.5."""
from ..train_hycoclip_vit_b import dataset, model, optim, train

model.curv_init = 0.5
model.learn_curv = False
