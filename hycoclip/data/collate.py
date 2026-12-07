"""
Collate that also tokenizes, so BPE tokenization runs in the DataLoader workers
instead of on the training process between two GPU steps.

Enabled with `train.tokenize_in_workers=True` (see `LazyFactory.build_dataloader`).
On a 192-sample local batch the main-process tokenizer took ~29 ms of a ~456 ms
step, during which the GPU idles (`_jobs/speed/bench_step.py`, 2026-11-26).

The model inputs are bitwise the same as before: the token ids are truncated and
padded by `hycoclip.tokenizer.pad_tokens`, which reproduces `encode_text`'s own
list handling. The raw strings stay in the batch.
"""
from __future__ import annotations

from hycoclip.config import LazyFactory
from hycoclip.data.webdataset_mapper import hier_chain_model_inputs
from hycoclip.tokenizer import Tokenizer, pad_tokens


class TokenizingCollate:
    """
    `LazyFactory.safe_collate`, plus for each key `k` in `keys` present in the
    batch a `(B, L)` int32 tensor `{k}_tokens`, and for `HierChainGroundedMapper`
    batches (`hier_mask` present) `hier_inputs`: the `hier_chain_model_inputs`
    dict with `hier_tokens` padded the same way.
    """

    def __init__(self, context_length: int, keys: tuple[str, ...] = ("text", "box_text")):
        self.context_length = context_length
        self.keys = tuple(keys)
        self._tokenizer = None  # built lazily, once per worker process

    def __call__(self, samples: list[dict]) -> dict:
        batch = LazyFactory.safe_collate(samples)
        if self._tokenizer is None:
            self._tokenizer = Tokenizer()
        for key in self.keys:
            if key in batch:
                batch[f"{key}_tokens"] = pad_tokens(self._tokenizer(batch[key]), self.context_length)
        if "hier_mask" in batch:
            hier = hier_chain_model_inputs(batch, self._tokenizer)
            hier["hier_tokens"] = pad_tokens(hier["hier_tokens"], self.context_length)
            batch["hier_inputs"] = hier
        return batch
