"""
Arm m0: aperture=meru, negatives=none. This is M0 itself -- byte-identical
to configs/train_hycoclip_vit_b.py (what M0 was actually launched from) in
every field except the newly-added model.entailment_cfg, which reproduces
the defaults M0 implicitly ran under (it predates entailment_cfg entirely).
See scripts/assert_configs_comparable.py for the cross-check against M0's
saved config.yaml.
"""
from ..train_hycoclip_vit_b import dataset, model, optim, train
# Aliased with a leading underscore: LazyConfig.load's module-namespace scan
# skips "private" (underscore-prefixed) names, so these frozen building
# blocks don't themselves leak into this config's top-level keys (only
# dataset/model/optim/train should appear there).
from ._frozen import APERTURE_MERU as _APERTURE_MERU, NEG_NONE as _NEG_NONE

model.entailment_cfg = dict(aperture=_APERTURE_MERU, negatives=_NEG_NONE)
