"""Arm hycoclip_vanila_20k_fast: hycoclip_vanila_20k with the throughput-only switches of
configs/arms/_fast.py (tokenize in workers, compiled encoders, fused AdamW). Same model,
loss, data and schedule; meant to be compared against output/training/hycoclip_vanila_20k
to confirm that the switches leave the results unchanged (up to run-to-run noise)."""
from .hycoclip_vanila_20k import dataset, model, optim, train
from ..arms._fast import FAST as _FAST

train.tokenize_in_workers = _FAST.tokenize_in_workers
train.compile = _FAST.compile
optim.optimizer.fused = _FAST.fused
