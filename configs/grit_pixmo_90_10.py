"""HyCoCLIP on GRIT + PixMoCap, ~90% / ~10% per batch.

Config-only: reuses hycoclip.data.webdataset_mapper.MixedIterableDataset and
GroundedDatasetTarMapper unchanged. PixMoCap's processed TARs carry the same
member layout GRIT does (child.jpg/.txt, numparents.txt, parentNNN.jpg/.txt),
so the existing mapper and the check_parent_keys_raw filter read it as-is.

Mixing is per SAMPLE with fixed weights, so each batch is 90/10 in
expectation (binomial around it), not exactly 90/10 by construction.

Both halves share model/optim/train and the GRIT preprocessing: the PixMoCap
branch is a deepcopy of the GRIT dataset node with tarfiles swapped, so the
two streams differ only in their source shards and shuffle-buffer size.

Diagnostics work unmodified: the dataset node carries a `tarfiles` key (the
GRIT glob) purely so scripts/train.py's `_C.dataset.tarfiles[0]` default
resolves. It is ignored when building the mix. See
hycoclip/data/mixed_dataset.py.
"""
import copy

from hycoclip.config import LazyCall as L
from hycoclip.data.mixed_dataset import mixed_dataset

from .train_hycoclip_vit_b import dataset as _grit, model, optim, train

train.num_iterations = 90000
# Extending the 30k run: on resume, re-warm LR 0 -> 0.5 x 5e-4 over 2k steps,
# then cosine to 0 at 90k (see LinearWarmupCosineDecayLR.rewarm).
train.rewarm_steps = 2000
train.rewarm_peak_mult = 0.5

GRIT_TARS  = "datasets/train/GRIT/tar_fitted/*.tar"
PIXMO_TARS = "/leonardo_work/IscrC_HyCo-V2/shared/datasets/PixMoCap/processed/*/*.tar"
PIXMO_FRACTION = 0.10

_pixmo = copy.deepcopy(_grit)
_pixmo.tarfiles = [PIXMO_TARS]
_pixmo.buffer_size = 1000          # ~10% of the stream, so ~10% of GRIT's buffer
_pixmo.initial_buffer_size = 500

# The inherited seeds interpolate relative to `dataset.*`; under the mix they
# sit at `dataset.datasets[i].*`, one level deeper. Re-anchor them absolutely
# so the depth change cannot silently break resolution.
for _d in (_grit, _pixmo):
    _d.seed = "${train.seed}"
    _d.mapper.seed = "${train.seed}"

dataset = L(mixed_dataset)(
    datasets=[_grit, _pixmo],
    weights=[1.0 - PIXMO_FRACTION, PIXMO_FRACTION],
    seed="${train.seed}",
    # Ignored when building the mix; present so scripts/train.py's diagnostics
    # default (`_C.dataset.tarfiles[0]`) resolves to the GRIT shard dir.
    tarfiles=[GRIT_TARS],
)
