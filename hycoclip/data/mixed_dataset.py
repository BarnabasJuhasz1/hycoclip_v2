"""Thin factory for mixed-corpus training (e.g. GRIT + PixMoCap).

Exists so a mixed config can expose a `tarfiles` key. `scripts/train.py`
picks its default diagnostics shard with `_C.dataset.tarfiles[0]`, which a
bare `MixedIterableDataset` node has no attribute for -- the run would die
at the first diagnostics step. Routing the config through this factory lets
`tarfiles` sit on the dataset node (naming the majority corpus, which is
also the right diagnostics source) while the actual dataset built is the
mix.

Kept as a separate module rather than a change to webdataset_mapper.py or
train.py so it cannot affect any run already training against those.
"""
from __future__ import annotations

from torch.utils.data import IterableDataset

from hycoclip.data.webdataset_mapper import MixedIterableDataset


def mixed_dataset(datasets: list[IterableDataset], weights: list[float],
                  seed: int = 0, tarfiles=None) -> MixedIterableDataset:
    """Build a `MixedIterableDataset`.

    Args:
        datasets: Already-instantiated sub-datasets (hydra instantiates the
            nested config nodes before calling this).
        weights: Per-dataset sampling weight, same order. Normalized inside.
        seed: Mixing seed; combined with worker id per DataLoader worker.
        tarfiles: ACCEPTED AND IGNORED for dataset construction. Present only
            so `_C.dataset.tarfiles` resolves for tooling that reads it
            (scripts/train.py's diagnostics default). Set it to the majority
            corpus's shard glob.
    """
    return MixedIterableDataset(datasets=datasets, weights=weights, seed=seed)
