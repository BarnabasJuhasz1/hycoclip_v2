"""Plain HyCoCLIP (meru aperture, negatives=none) with curvature fixed at c=2.0, 20k iterations."""
from ..train_hycoclip_vit_b import dataset, model, optim, train

model.curv_init = 2.0
model.learn_curv = False
train.num_iterations = 20000
