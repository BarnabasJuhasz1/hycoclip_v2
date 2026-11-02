#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Evaluate a trained model using implementations from `hycoclip.evaluation` module.

Scores come from `hycoclip.evaluation.scoring`, shared with scripts/eval_*_modes.py:
hyperbolic models (MERU subclasses of hycoclip.models / hycoclip.models2) are scored by
Lorentz distance ("dist", default) and optionally by angle ("ang"); Euclidean CLIP models by
cosine ("ang"). Any other model class is an error. Result keys are prefixed by the mode,
e.g. `dist_imagenet`, `ang_coco_t2i_r5`, `dist_TIE`.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate
from loguru import logger

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.evaluation import scoring
from hycoclip.utils.checkpointing import CheckpointManager


parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--config", help="Path to an evaluation config file (.py)")
_AA("--checkpoint-path", help="Path to checkpoint of a trained HyCoCLIP/MERU/CLIP model.")
_AA("--train-config", help="Path to train config (.yaml/py) for given checkpoint.")
_AA("--output-json", default=None,
    help="Write results_dict as JSON here (e.g. for scripts/compare_arms.py "
         "to read). Defaults to 'eval_<config-basename>.json' next to "
         "--checkpoint-path.")
_AA("--modes", default=None,
    help="Comma-separated scoring rules, e.g. 'dist,ang'. Default: 'dist' for hyperbolic models, "
         "'ang' for Euclidean CLIP models. See hycoclip/evaluation/scoring.py.")


def main(_A: argparse.Namespace):
    device = (
        torch.cuda.current_device()
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    # Create evaluation and training config objects.
    _C_TRAIN = LazyConfig.load(_A.train_config)
    _C = LazyConfig.load(_A.config)
    if _A.modes is not None:
        _C.evaluator.modes = [m.strip() for m in _A.modes.split(",") if m.strip()]
    logger.info(OmegaConf.to_yaml(_C))

    print("C_TRAIN: ", _C_TRAIN)

    logger.info("Command line args:")
    for arg in vars(_A):
        logger.info(f"{arg:<20}: {getattr(_A, arg)}")

    logger.info(f"Evaluating checkpoint in {_A.checkpoint_path}...")

    # Create a fresh model and evaluator for every checkpoint, so the evaluator
    # is free to modify the model weights (e.g. remove projection layers).
    evaluator = instantiate(_C.evaluator)
    model = LazyFactory.build_model(_C_TRAIN, device).eval()
    step = CheckpointManager(model=model).load(_A.checkpoint_path)
    space = scoring.embedding_space(model)   # TypeError for an unrecognised model class
    logger.info(f"model={type(model).__module__}.{type(model).__name__} space={space} "
                f"kappa={scoring.curvature(model)} step={step}")

    results_dict = evaluator(model)

    # Log results for copy-pasting to spreadsheet, including checkpoint path.
    header = ",".join(results_dict.keys())
    numbers = ",".join([f"{num:.1f}" for num in results_dict.values()])

    logger.info(f"copypaste: {_A.checkpoint_path}")
    logger.info(f"\ncopypaste below:\n{header}\n{numbers}")

    output_json = _A.output_json
    if output_json is None:
        config_name = os.path.splitext(os.path.basename(_A.config))[0]
        if not config_name.startswith("eval_"):
            config_name = f"eval_{config_name}"
        output_json = os.path.join(os.path.dirname(_A.checkpoint_path), f"{config_name}.json")
    serializable = {k: (v.item() if torch.is_tensor(v) else float(v)) for k, v in results_dict.items()}
    with open(output_json, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info(f"Wrote results_dict to {output_json}")


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
