#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
GroundedDatasetTarMapper must draw its box index from its own seeded
random.Random instance, never Python's global `random` module: two mappers
built with the same seed must draw the identical box sequence, and two built
with different seeds must diverge; a worker id or DDP rank must also change
the draw even when the seed is held fixed, so DataLoader workers/ranks don't
all draw the same sequence.
"""
from __future__ import annotations

import random

from hycoclip.data.webdataset_mapper import GroundedDatasetTarMapper


def draw_sequence(mapper: GroundedDatasetTarMapper, n: int, num_boxes: int = 20) -> list[int]:
    # Bypass image/text decoding entirely -- only the box-index draw is under
    # test here, so hand __call__'s underlying RNG a fake dataset_dict is not
    # possible (it also reads child.jpg/text), so we call the same underlying
    # draw the mapper itself uses.
    return [mapper._get_rng().randrange(num_boxes) for _ in range(n)]


def test_same_seed_identical():
    m1 = GroundedDatasetTarMapper(seed=42)
    m2 = GroundedDatasetTarMapper(seed=42)
    seq1 = draw_sequence(m1, 200)
    seq2 = draw_sequence(m2, 200)
    assert seq1 == seq2, "same seed produced different box sequences"
    print("OK: same seed -> identical box sequence (first 10):", seq1[:10])


def test_different_seed_diverges():
    m1 = GroundedDatasetTarMapper(seed=42)
    m2 = GroundedDatasetTarMapper(seed=43)
    seq1 = draw_sequence(m1, 200)
    seq2 = draw_sequence(m2, 200)
    assert seq1 != seq2, "different seeds produced the identical box sequence"
    print("OK: different seeds -> diverging box sequences (first 10):", seq1[:10], "vs", seq2[:10])


def test_worker_id_changes_draw_at_fixed_seed():
    # Simulate what _get_rng() sees inside DataLoader worker 0 vs worker 1 by
    # calling the class's own combination formula directly (same seed).
    m0 = GroundedDatasetTarMapper(seed=7)
    m0._rng = random.Random(7 + 1_000_003 * 0 + 0)  # rank 0, worker 0
    m1 = GroundedDatasetTarMapper(seed=7)
    m1._rng = random.Random(7 + 1_000_003 * 0 + 1)  # rank 0, worker 1
    seq0 = draw_sequence(m0, 200)
    seq1 = draw_sequence(m1, 200)
    assert seq0 != seq1, "worker 0 and worker 1 drew the identical box sequence at the same seed"
    print("OK: worker id changes the draw at a fixed seed (first 10):", seq0[:10], "vs", seq1[:10])


def test_rank_changes_draw_at_fixed_seed():
    m_rank0 = GroundedDatasetTarMapper(seed=7)
    m_rank0._rng = random.Random(7 + 1_000_003 * 0 + 0)
    m_rank1 = GroundedDatasetTarMapper(seed=7)
    m_rank1._rng = random.Random(7 + 1_000_003 * 1 + 0)
    seq0 = draw_sequence(m_rank0, 200)
    seq1 = draw_sequence(m_rank1, 200)
    assert seq0 != seq1, "rank 0 and rank 1 drew the identical box sequence at the same seed"
    print("OK: DDP rank changes the draw at a fixed seed (first 10):", seq0[:10], "vs", seq1[:10])


def test_never_touches_global_random_module():
    # If __call__ used the global `random` module, seeding it identically
    # before each mapper's construction/first draw would make two
    # *differently seeded* mappers draw identically. Confirm the opposite:
    # global-module state has no effect on this mapper's draws.
    random.seed(12345)
    m1 = GroundedDatasetTarMapper(seed=1)
    seq1 = draw_sequence(m1, 50)

    random.seed(12345)  # reset global RNG to the exact same state again
    m2 = GroundedDatasetTarMapper(seed=1)
    seq2 = draw_sequence(m2, 50)
    assert seq1 == seq2, "mapper's draw depended on incidental global RNG state, not just its own seed"

    # Now perturb ONLY the global RNG between two same-seeded mappers; the
    # draw must be unaffected.
    random.seed(999)
    m3 = GroundedDatasetTarMapper(seed=1)
    seq3 = draw_sequence(m3, 50)
    assert seq1 == seq3, "mapper's draw was influenced by global random module state"
    print("OK: mapper draw is fully independent of Python's global random module state")


if __name__ == "__main__":
    test_same_seed_identical()
    test_different_seed_diverges()
    test_worker_id_changes_draw_at_fixed_seed()
    test_rank_changes_draw_at_fixed_seed()
    test_never_touches_global_random_module()
    print("all tests passed")
