from __future__ import annotations

from pathlib import Path

from loguru import logger
import pickle

import torch
from collections import defaultdict
import networkx as nx
import csv

from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.class_names import CLASS_NAMES
from hycoclip.tokenizer import Tokenizer
from hycoclip.evaluation.classification import ZeroShotClassificationEvaluator
import nltk
nltk.download('wordnet')
from nltk.corpus import wordnet as wn


IMAGENET_SYNSET_ORDER = 'assets/imagenet_synset/all_synsets.pkl'
IMAGENET_WORDNET_GRAPH = 'assets/imagenet_synset/imagenet_isa.txt'
ANCESTOR_INDICES = 'assets/imagenet_synset/all_ancestors_indices.pkl'

def def_value():
    return "Not Present"

def create_nx_graph_from_edges(edge_file):
    """
    Create a NetworkX DiGraph object from a file containing edges of the graph.
    """
    synset_map = {}

    for s in wn.all_synsets():
        synset_map[s.offset()] = s.name().split('.')[0]

    graph = nx.DiGraph()
    edge_dict = defaultdict(def_value)
    synset_to_label = defaultdict(def_value)

    with open(edge_file, 'r') as f:
        reader = csv.reader(f, delimiter=' ')
        for row in reader:
            edge_dict.setdefault(row[0], []).append(row[1])
            if row[0] not in list(graph.nodes):
                graph.add_node(row[0])
                synset_to_label[row[0]] = synset_map[int(row[0][1:])]
            if row[1] not in list(graph.nodes):
                graph.add_node(row[1])
                synset_to_label[row[1]] = synset_map[int(row[1][1:])]

    for parent, children in edge_dict.items():
      for child in children:
        graph.add_edge(parent, child)

    return graph


def hierarchical_based_metrics(predicted_labels, true_labels, ancestor_indices, graph, synsets_ordering):
    """
    Calculate Hierarchical metrics
    """
    undirected_graph = graph.to_undirected()
    tree_induced_error = 0
    least_common_ancestor = 0
    jaccard = 0
    hierarchical_precision = 0
    hierarchical_recall = 0
    
    for _b in range(predicted_labels.size(0)):
        pred_label = predicted_labels[_b]
        pred_synset = synsets_ordering[pred_label]
        true_label = true_labels[_b]
        true_synset = synsets_ordering[true_label]
        pred_ancestors = ancestor_indices[pred_label]
        true_ancestors = ancestor_indices[true_label]
        pred_ancestors = set(pred_ancestors)
        true_ancestors = set(true_ancestors)

        intersection = pred_ancestors.intersection(true_ancestors)
        union = pred_ancestors.union(true_ancestors)

        tree_induced_error += nx.shortest_path_length(undirected_graph, source=pred_synset, target=true_synset)
        least_common_ancestor += len(pred_ancestors) - len(intersection) + 1 # +1 for the actual class label
        jaccard += len(intersection) / len(union)
        hierarchical_precision += len(intersection) / len(pred_ancestors)
        hierarchical_recall += len(intersection) / len(true_ancestors)
        
    return tree_induced_error, least_common_ancestor, jaccard, hierarchical_precision, hierarchical_recall, predicted_labels.size(0)


class ImageNetHierarchy:
    """The WordNet inputs of the hierarchical metrics (synset order, ancestor indices, is-a graph), loaded once."""

    KEYS = ("TIE", "LCA", "J", "PH", "RH")

    def __init__(self):
        self.synset_order = pickle.load(open(IMAGENET_SYNSET_ORDER, "rb"))
        self.ancestors = pickle.load(open(ANCESTOR_INDICES, "rb"))
        self.graph = create_nx_graph_from_edges(IMAGENET_WORDNET_GRAPH)

    def metrics(self, preds, labels) -> dict[str, float]:
        """Per-image means of TIE / LCA / Jaccard / hierarchical precision / recall."""
        tie, lca, jac, hp, hr, n = hierarchical_based_metrics(
            preds, labels, self.ancestors, self.graph, self.synset_order)
        return dict(zip(self.KEYS, (tie / n, lca / n, jac / n, hp / n, hr / n)))


class HierarchicalMetricsEvaluator(ZeroShotClassificationEvaluator):
    """
    Evaluate model performance on Hierarchical metrics:
    1. Tree Induced Error (TIE)
    2. Least Common Ancestor (LCA)
    3. Jaccard Similarity
    4. Hierarchical Precision
    5. Hierarchical Recall

    Class embeddings, image encoding (batch size 64, as zero-shot classification) and
    scores are those of `ZeroShotClassificationEvaluator` / `hycoclip.evaluation.scoring`.
    Results are keyed `<mode>_TIE`, `<mode>_LCA`, `<mode>_J`, `<mode>_PH`, `<mode>_RH`
    (one dataset, ImageNet, is expected).
    """

    @torch.inference_mode()
    def __call__(self, model) -> dict[str, float]:
        model = model.eval()
        space = S.embedding_space(model)
        modes = S.resolve_modes(space, self._modes)
        kappa = S.curvature(model)
        logger.info(f"Hierarchical metrics: {space} model, kappa={kappa}, modes={modes}")
        tokenizer = Tokenizer()
        hierarchy = ImageNetHierarchy()

        results_dict = {}
        for dname, prompts in self._datasets_and_prompts.items():
            class_names = CLASS_NAMES[dname]
            classifier = S.class_embeddings(model, tokenizer, class_names, prompts)
            image_feats, labels = self._encode_images(model, dname)

            for m in modes:
                preds = S.predict(image_feats, classifier, S.score_fn(m, kappa))
                res = hierarchy.metrics(preds, labels)
                results_dict.update({f"{m}_{k}": v for k, v in res.items()})
                logger.info(
                    f"Hierarchical evaluation: {dname}, {len(image_feats)} images, "
                    f"{len(class_names)} classes, mode {m} \n[tie score: {res['TIE']:.3f}, lca score: {res['LCA']:.3f}, "
                    f"jaccard similarity: {res['J']:.3f}, hierarchical precision: {res['PH']:.3f}, "
                    f"hierarchical recall: {res['RH']:.3f}] "
                )

        return results_dict
