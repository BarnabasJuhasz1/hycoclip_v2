"""
Freeze the BREEDS Entity-13 / Entity-30 class sets (Santurkar et al., ICLR 2021) to JSON, for the
coarse-label zero-shot classification in scripts/round2_evals.py.

A port of the code path of robustness.tools.breeds_helpers.make_entity13 / make_entity30
(github.com/MadryLab/robustness; robustness is not installed here) with split="rand", the BREEDS
benchmark setting: ClassHierarchy (parent graph, top-down levels by longest path, reachable
leaves), BreedsDatasetGenerator.get_superclasses(level, Nsubclasses, balanced=True,
random_seed=2) and split_superclass(split_type="rand"), one RandomState(2) shared across the
superclasses in sorted order. Input: the hierarchy files of github.com/MadryLab/BREEDS-Benchmarks
imagenet_class_hierarchy/modified/. A superclass's ImageNet classes = source + target subclasses
(20 for Entity-13, 8 for Entity-30).

    python scripts/build_breeds_sets.py --breeds-dir /leonardo_scratch/large/userexternal/astanic0/anja/datasets/breeds
"""
import argparse
import json
import os

import networkx as nx
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--breeds-dir", default="/leonardo_scratch/large/userexternal/astanic0/anja/datasets/breeds")

ROOT = "n00001740"
SETS = {"entity13": dict(level=3, n_sub=20), "entity30": dict(level=4, n_sub=8)}


class Hierarchy:
    def __init__(self, info_dir: str):
        with open(os.path.join(info_dir, "dataset_class_info.json")) as f:
            class_info = json.load(f)
        with open(os.path.join(info_dir, "class_hierarchy.txt")) as f:
            edges = [line.strip().split() for line in f]
        with open(os.path.join(info_dir, "node_names.txt")) as f:
            names = dict(line.strip().split("\t") for line in f)
        self.leaf_ids = [c[1] for c in class_info]
        self.leaf_num = {c[1]: c[0] for c in class_info}
        self.names = names

        full = {}
        for p, c in edges:
            full.setdefault(p, {})[c] = 1
        full_graph = nx.DiGraph(full)
        # Backward BFS from the leaves: the part of the graph above the ImageNet classes.
        parents, todo = {}, [n for n in self.leaf_ids if n in full_graph.nodes()]
        while todo:
            nxt = []
            for w in todo:
                for p in full_graph.predecessors(w):
                    parents.setdefault(p, {})[w] = 1
                    nxt.append(p)
            todo = set(nxt)
        self.graph = nx.DiGraph(parents)

        # Top-down level of every node = its longest path from the root.
        self.level, todo = {}, [(ROOT, 0)]
        while todo:
            nxt = []
            for n, d in todo:
                self.level[n] = max(d, self.level.get(n, d))
                nxt.extend((c, d + 1) for c in self.graph.successors(n))
            todo = nxt

    def leaves_reachable(self, n: str) -> set:
        leaves, todo = set(), [n]
        while todo:
            nxt = []
            for w in todo:
                for c in self.graph.successors(w):
                    (leaves.add(c) if c in self.leaf_ids else nxt.append(c))
            todo = set(nxt)
        return leaves | {n} if n in self.leaf_ids else leaves

    def split_rand(self, superclass: str, n_sub: int, rng) -> tuple[list[int], list[int]]:
        """split_superclass(split_type="rand", balanced=True)."""
        desc = sorted(self.graph.successors(superclass))
        while len(desc) == 1:
            desc = sorted(self.graph.successors(desc[0]))
        pool = [leaf for d in desc for leaf in sorted(self.leaves_reachable(d))]
        nh = n_sub // 2
        sel = rng.choice(sorted(pool), nh * 2, replace=False)
        return [self.leaf_num[s] for s in sel[:nh]], [self.leaf_num[s] for s in sel[nh:]]

    def superclasses(self, level: int, n_sub: int, seed: int = 2):
        """get_superclasses(level, Nsubclasses=n_sub, split="rand", ancestor=None, balanced=True)."""
        rng = np.random.RandomState(seed)
        rel = sorted(n for n, lv in self.level.items() if lv == level)
        keep = [n for n in rel if len(self.leaves_reachable(n)) >= n_sub]
        splits = [self.split_rand(sc, n_sub, rng) for sc in keep]
        return keep, [self.names.get(n, n) for n in keep], splits


def main(_A):
    h = Hierarchy(_A.breeds_dir)
    for name, kw in SETS.items():
        wnids, names, splits = h.superclasses(**kw)
        subclasses = [sorted(int(i) for i in s + t) for s, t in splits]
        flat = [i for s in subclasses for i in s]
        assert len(flat) == len(set(flat)), f"{name}: a class is in two superclasses"
        out = {"source": f"port of robustness breeds_helpers.make_{name}(split='rand'); source + target",
               "superclass_wnids": wnids, "superclass_names": names, "subclasses": subclasses,
               "imagenet_wnids": h.leaf_ids}
        path = os.path.join(_A.breeds_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"{name}: {len(wnids)} superclasses x {sorted(set(map(len, subclasses)))} classes "
              f"= {len(flat)} ImageNet classes -> {path}")
        print("  " + "; ".join(names))


if __name__ == "__main__":
    main(parser.parse_args())
