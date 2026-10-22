#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Two mappings from the 120 cifar100_hier class labels (20 coarse + 100 fine,
see hycoclip.probe_sets.CIFAR100_HIERARCHY) to WordNet noun synsets, used to
build `d_tree` (shortest_path_distance in the WordNet hypernym/hyponym
graph) for geometry_report/decomposition.py's Number 5 on real data:

  MANUAL_SYNSETS: hand-disambiguated (see the comment on every entry that
      isn't the unambiguous, obviously-correct first sense).
  naive_synset(label): the sensitivity check -- no disambiguation at all,
      just `wordnet.synsets(last_token)[0]` (WordNet's own default sense
      ranking, on the LAST underscore-split token, so "maple_tree" probes
      "tree" and "sweet_pepper" probes "pepper").

Run `nltk.download('wordnet')` once before use (downloaded automatically by
`ensure_wordnet()` below if missing).

Known, unavoidable structural collisions in the coarse-label manual mapping
(WordNet has no synset distinguishing these -- both members of each pair
resolve to the IDENTICAL synset, so d_tree between them is exactly 0):
  medium-sized_mammals == small_mammals -> both `mammal.n.01`
  vehicles_1 == vehicles_2 -> both `vehicle.n.01`
"""
from __future__ import annotations


def ensure_wordnet() -> None:
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet")


# --------------------------------------------------------------------------
# (a) Manual disambiguation
# --------------------------------------------------------------------------
# Format: "label": "synset.pos.NN". Every entry the task explicitly flagged
# as ambiguous (crab, ray, seal, shrew, tank, mouse, otter, plain, bottle,
# keyboard, maple_tree, palm_tree, willow_tree) has a comment naming the
# sense actually chosen and what the naive top-ranked alternative would have
# picked instead (verified against `wordnet.synsets(word)` at write time).

MANUAL_SYNSETS: dict[str, str] = {
    # ---- coarse (20) ----
    "aquatic_mammals": "aquatic_mammal.n.01",
    "fish": "fish.n.01",
    "flowers": "flower.n.01",
    "food_containers": "container.n.01",              # no "food_container" synset; nearest general parent
    "fruit_and_vegetables": "produce.n.01",            # "fresh fruits and vegetable grown for the market" -- spans both
    "household_electrical_devices": "electrical_device.n.01",  # drops "household"; no compound synset exists
    "household_furniture": "furniture.n.01",
    "insects": "insect.n.01",
    "large_carnivores": "carnivore.n.01",
    "large_man-made_outdoor_things": "structure.n.01",
    "large_natural_outdoor_scenes": "natural_object.n.01",
    "large_omnivores_and_herbivores": "herbivore.n.01",  # imperfect: half the category (camel/cattle/chimp/elephant) is omnivorous too; no combined synset exists
    "medium-sized_mammals": "mammal.n.01",              # WordNet has no size-based mammal split -- collides with small_mammals below
    "non-insect_invertebrates": "invertebrate.n.01",
    "people": "person.n.01",
    "reptiles": "reptile.n.01",
    "small_mammals": "mammal.n.01",                     # same synset as medium-sized_mammals -- see module docstring
    "trees": "tree.n.01",
    "vehicles_1": "vehicle.n.01",
    "vehicles_2": "vehicle.n.01",                       # same synset as vehicles_1 -- see module docstring

    # ---- fish ----
    "aquarium_fish": "fish.n.01",   # not a real taxonomic category; CIFAR-100 uses it for generic tropical/aquarium fish
    "flatfish": "flatfish.n.01",
    "ray": "ray.n.07",              # the cartilaginous fish -- naive top sense is "beam.n.04" (a column of light), wrong
    "shark": "shark.n.01",
    "trout": "trout.n.01",

    # ---- aquatic_mammals ----
    "beaver": "beaver.n.07",        # the animal -- naive top sense is "beaver.n.01" (the FUR), wrong
    "dolphin": "dolphin.n.02",      # the cetacean -- naive top sense is "dolphinfish.n.02" (a different fish), wrong
    "otter": "otter.n.02",          # the animal -- naive top sense is "otter.n.01" (the FUR), wrong
    "seal": "seal.n.09",            # the marine mammal -- naive top sense is "sealing_wax.n.01", wrong
    "whale": "whale.n.02",          # the cetacean -- naive top sense is "giant.n.04" (a large person), wrong

    # ---- flowers ----
    "orchid": "orchid.n.01",
    "poppy": "poppy.n.01",
    "rose": "rose.n.01",
    "sunflower": "sunflower.n.01",
    "tulip": "tulip.n.01",

    # ---- food_containers ----
    "bottle": "bottle.n.01",        # unambiguous top sense, listed among the flagged set regardless
    "bowl": "bowl.n.01",
    "can": "can.n.01",
    "cup": "cup.n.01",
    "plate": "plate.n.04",          # the dish -- naive top sense is "home_plate.n.01" (baseball), wrong

    # ---- fruit_and_vegetables ----
    "apple": "apple.n.01",
    "mushroom": "mushroom.n.01",
    "orange": "orange.n.01",
    "pear": "pear.n.01",
    "sweet_pepper": "sweet_pepper.n.01",

    # ---- household_electrical_devices ----
    "clock": "clock.n.01",
    "keyboard": "keyboard.n.01",    # covers "piano or organ or typewriter or typesetting machine or computer or the like" -- CIFAR-100's image content for this class is a musical (piano-style) keyboard, within this same synset
    "lamp": "lamp.n.02",            # the physical light fixture -- naive top sense "lamp.n.01" is the abstract "artificial source of illumination"
    "telephone": "telephone.n.01",
    "television": "television_receiver.n.01",  # the device -- naive top senses "television.n.01/.n.02" are the broadcasting medium

    # ---- household_furniture ----
    "bed": "bed.n.01",
    "chair": "chair.n.01",
    "couch": "couch.n.01",
    "table": "table.n.02",          # the furniture piece -- naive top sense "table.n.01" is a data table
    "wardrobe": "wardrobe.n.01",

    # ---- insects ----
    "bee": "bee.n.01",
    "beetle": "beetle.n.01",
    "butterfly": "butterfly.n.01",
    "caterpillar": "caterpillar.n.01",
    "cockroach": "cockroach.n.01",

    # ---- large_carnivores ----
    "bear": "bear.n.01",
    "leopard": "leopard.n.02",      # the animal -- naive top sense "leopard.n.01" is the PELT
    "lion": "lion.n.01",
    "tiger": "tiger.n.02",          # the animal -- naive top sense "tiger.n.01" is "a fierce or audacious person"
    "wolf": "wolf.n.01",

    # ---- large_man-made_outdoor_things ----
    "bridge": "bridge.n.01",
    "castle": "castle.n.02",        # the fortified building -- naive top sense "palace.n.01" is a related but distinct concept
    "house": "house.n.01",
    "road": "road.n.01",
    "skyscraper": "skyscraper.n.01",

    # ---- large_natural_outdoor_scenes ----
    "cloud": "cloud.n.02",          # the sky object (visible water/ice mass) -- naive top sense "cloud.n.01" is any particle collection (e.g. smoke)
    "forest": "forest.n.01",
    "mountain": "mountain.n.01",
    "plain": "plain.n.01",          # the landform -- unambiguous top sense, listed among the flagged set regardless
    "sea": "sea.n.01",

    # ---- large_omnivores_and_herbivores ----
    "camel": "camel.n.01",
    "cattle": "cattle.n.01",
    "chimpanzee": "chimpanzee.n.01",
    "elephant": "elephant.n.01",
    "kangaroo": "kangaroo.n.01",

    # ---- medium-sized_mammals ----
    "fox": "fox.n.01",
    "porcupine": "porcupine.n.01",
    "possum": "opossum.n.02",
    "raccoon": "raccoon.n.01",
    "skunk": "skunk.n.04",          # the animal -- naive top sense "rotter.n.01" is "a despicable person"

    # ---- non-insect_invertebrates ----
    "crab": "crab.n.01",            # the animal -- unambiguous top sense (naive top sense would already get this right), listed among the flagged set regardless
    "lobster": "lobster.n.01",
    "snail": "snail.n.01",
    "spider": "spider.n.01",
    "worm": "worm.n.01",

    # ---- people ----
    "baby": "baby.n.01",
    "boy": "boy.n.01",
    "girl": "girl.n.01",
    "man": "man.n.01",
    "woman": "woman.n.01",

    # ---- reptiles ----
    "crocodile": "crocodile.n.01",
    "dinosaur": "dinosaur.n.01",
    "lizard": "lizard.n.01",
    "snake": "snake.n.01",
    "turtle": "turtle.n.02",        # the animal -- naive top sense "turtleneck.n.01" is the sweater

    # ---- small_mammals ----
    "hamster": "hamster.n.01",
    "mouse": "mouse.n.01",          # the animal -- unambiguous top sense (naive would already get this right), listed among the flagged set regardless
    "rabbit": "rabbit.n.01",
    "shrew": "shrew.n.02",          # the animal -- naive top sense "shrew.n.01" is "a scolding nagging bad-tempered woman"
    "squirrel": "squirrel.n.01",

    # ---- trees ----
    "maple_tree": "maple.n.02",     # the tree -- naive last-token heuristic probes "tree" -> generic "tree.n.01", losing the species
    "oak_tree": "oak.n.02",         # the tree -- naive last-token heuristic loses the species the same way; also "oak.n.01" (naive first sense of "oak" itself) is the WOOD
    "palm_tree": "palm.n.03",       # the tree -- naive last-token heuristic loses the species; also "palm.n.01" (naive first sense of "palm") is the hand
    "pine_tree": "pine.n.01",       # the tree -- naive last-token heuristic loses the species
    "willow_tree": "willow.n.01",   # the tree -- naive last-token heuristic loses the species; naive first sense of "willow" itself would still get this right, but "tree" alone would not

    # ---- vehicles_1 ----
    "bicycle": "bicycle.n.01",
    "bus": "bus.n.01",
    "motorcycle": "motorcycle.n.01",
    "pickup_truck": "pickup.n.01",
    "train": "train.n.01",

    # ---- vehicles_2 ----
    "lawn_mower": "lawn_mower.n.01",
    "rocket": "rocket.n.01",
    "streetcar": "streetcar.n.01",
    "tank": "tank.n.01",            # the armored vehicle -- naive top sense is ALSO tank.n.01 here (coincidentally correct), but flagged since "tank.n.02" (storage vessel) is a very close runner-up
    "tractor": "tractor.n.01",
}


# --------------------------------------------------------------------------
# (b) The paper's mappings (arXiv 2607.05268, Tables 27/28)
# --------------------------------------------------------------------------
# "paper": Table 27 pins exactly these 13 fine classes; "the remaining 87/100
# CIFAR classes retain their naive candidate sets". "paper_naive" (Table 28):
# every class uses its naive candidate set. A naive candidate set is the top
# three WordNet noun synsets of the LAST underscore-split token, and the
# distance between two classes is the MINIMUM shortest path over all
# candidate pairs. The paper evaluates leaf pairs only, so it never defines
# coarse labels -- both paper mappings fall back to MANUAL_SYNSETS for those.
PAPER_TABLE27_SYNSETS: dict[str, str] = {
    "seal": "seal.n.09",
    "ray": "ray.n.07",
    "turtle": "turtle.n.02",
    "skunk": "skunk.n.04",
    "whale": "whale.n.02",
    "dolphin": "dolphin.n.02",
    "sweet_pepper": "bell_pepper.n.02",
    "plate": "plate.n.04",
    "maple_tree": "maple.n.02",
    "oak_tree": "oak.n.02",
    "palm_tree": "palm.n.03",
    "pine_tree": "pine.n.01",
    "willow_tree": "willow.n.01",
}
NAIVE_TOP_K = 3
MAPPINGS = ("paper", "paper_naive", "manual", "naive")


def naive_candidates(label: str, k: int = NAIVE_TOP_K) -> list:
    from nltk.corpus import wordnet as wn
    return wn.synsets(label.split("_")[-1], pos=wn.NOUN)[:k]


def build_candidates(mapping: str = "paper") -> dict:
    """{label: [Synset, ...]} for all 120 cifar100_hier labels. Single-element
    lists for "manual"/"naive"; up to NAIVE_TOP_K candidates for the
    paper mappings' unpinned fine classes."""
    ensure_wordnet()
    from nltk.corpus import wordnet as wn
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hycoclip.probe_sets import CIFAR100_HIERARCHY

    if mapping in ("manual", "naive"):
        return {label: [s] for label, s in build_mapping(mapping).items()}
    if mapping not in ("paper", "paper_naive"):
        raise ValueError(f"Unknown mapping: {mapping!r} (choose from {MAPPINGS})")
    out = {coarse: [wn.synset(MANUAL_SYNSETS[coarse])] for coarse in CIFAR100_HIERARCHY}
    for fines in CIFAR100_HIERARCHY.values():
        for label in fines:
            if mapping == "paper" and label in PAPER_TABLE27_SYNSETS:
                out[label] = [wn.synset(PAPER_TABLE27_SYNSETS[label])]
            else:
                cands = naive_candidates(label)
                if not cands:
                    raise ValueError(f"No WordNet noun synset for {label!r} ({mapping} mapping)")
                out[label] = cands
    return out


def naive_synset(label: str):
    """No disambiguation: WordNet's own default sense of the LAST
    underscore-split token. E.g. "maple_tree" -> synsets("tree")[0],
    "sweet_pepper" -> synsets("pepper")[0]. Returns None if WordNet has no
    noun synset for that token at all."""
    from nltk.corpus import wordnet as wn
    last_token = label.split("_")[-1]
    synsets = wn.synsets(last_token, pos=wn.NOUN)
    return synsets[0] if synsets else None


def raw_label(sample_key: str) -> str:
    """"coarse:aquatic_mammals" -> "aquatic_mammals"; "fine:beaver" -> "beaver"
    -- cifar100_hier's npz `sample_key` convention (see hycoclip.probe_sets)."""
    return sample_key.split(":", 1)[1]


def tree_distance_matrix(sample_keys, mapping: str = "paper"):
    """(len(sample_keys), len(sample_keys)) WordNet shortest_path_distance
    matrix, in the exact order of `sample_keys` (cifar100_hier's
    npz["sample_key"], e.g. "coarse:aquatic_mammals"/"fine:beaver"). With
    several candidate synsets per label, the minimum over candidate pairs
    (the paper's naive-candidate convention, see build_candidates)."""
    import numpy as np
    cands = build_candidates(mapping)
    per_node = [cands[raw_label(k)] for k in sample_keys]
    n = len(per_node)
    D = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            ds = [s.shortest_path_distance(t) for s in per_node[a] for t in per_node[b]]
            ds = [d for d in ds if d is not None]
            if not ds:
                raise ValueError(f"No WordNet path between {sample_keys[a]!r} and {sample_keys[b]!r} "
                                  f"({per_node[a]} / {per_node[b]}) -- mapping={mapping!r}")
            D[a, b] = D[b, a] = float(min(ds))
    return D


def build_mapping(mapping: str = "manual"):
    """Returns {label: Synset} for all 120 cifar100_hier labels (matching
    hycoclip.probe_sets.CIFAR100_HIERARCHY's coarse/fine label spelling).
    `mapping`: "manual" or "naive"."""
    ensure_wordnet()
    from nltk.corpus import wordnet as wn
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hycoclip.probe_sets import CIFAR100_HIERARCHY

    labels = list(CIFAR100_HIERARCHY.keys())
    for fines in CIFAR100_HIERARCHY.values():
        labels.extend(fines)

    out = {}
    for label in labels:
        if mapping == "manual":
            out[label] = wn.synset(MANUAL_SYNSETS[label])
        elif mapping == "naive":
            s = naive_synset(label)
            if s is None:
                raise ValueError(f"No WordNet noun synset for {label!r} (naive mapping)")
            out[label] = s
        else:
            raise ValueError(f"Unknown mapping: {mapping!r}")
    return out
