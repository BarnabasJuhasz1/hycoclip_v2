"""Throughput-only training switches: no change to the model, loss, data or schedule.

Data only (config modules imported by other configs are turned into DictConfigs,
so they cannot export functions). An arm opts in with:

    from ..arms._fast import FAST as _FAST
    train.tokenize_in_workers = _FAST.tokenize_in_workers
    train.compile = _FAST.compile
    optim.optimizer.fused = _FAST.fused

  train.tokenize_in_workers  BPE tokenization in the DataLoader workers (hycoclip/data/collate.py)
                             instead of on the training process between two GPU steps
                             (hycoclip.models2 models only: the legacy hycoclip/models.py
                             encode_text takes token lists, not the padded tensor)
  train.compile              nn.Module.compile() of model.visual and model.textual (scripts/train.py);
                             text right-padded to multiples of 16 so the compiled text tower
                             sees few shapes (exact: causal mask, features read at [EOT])
  optim.optimizer.fused      fused AdamW kernel (same update rule as the default foreach AdamW)

Measured 2026-11-26 (_jobs/speed/): one A100, hycoclip_vanila_20k, 192 samples/GPU,
456 -> 342 ms/step; real 4-GPU train.py, vanila 0.499 -> 0.375 s/iter and
U1_noscore (c12_hierchain_undetach_noscore) 0.537 -> 0.411 s/iter. Results differ
from a run without these switches only by floating-point rounding (other kernels).
"""

FAST = dict(
    tokenize_in_workers=True,
    compile=dict(visual=True, textual=True, text_pad_multiple=16),
    fused=True,
)
