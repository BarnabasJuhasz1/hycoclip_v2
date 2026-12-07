#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

# Modified from github.com/facebookresearch/meru

"""
Train a HyCoCLIP, MERU or CLIP model based on parameters specified by a config file.
"""
import argparse
import faulthandler
import json
import signal
import time
import random
from pathlib import Path
import socket

import torch
import numpy as np
from loguru import logger
from omegaconf import OmegaConf
# from torch.cuda import amp
import torch.amp as amp
from torch.nn.parallel import DistributedDataParallel
# SummaryWriter is imported inside main(): torch.utils.tensorboard imports TensorFlow
# when it is installed, and spawned DataLoader workers re-import this module.

import hycoclip.utils.distributed as dist
from hycoclip import diagnostics
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.data.webdataset_mapper import GroundedDatasetTarMapper, ImageTextWebDataset, hier_chain_model_inputs
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager
from hycoclip.utils.timer import Timer

from hycoclip.models import HyCoCLIP, HyCoCLIP_Re_Weight, HyCoCLIP_Re_Modulate, HyCoCLIP_Re_Combined
from hycoclip.new_models.re_weight_DinContrastive import HyCoCLIP_Re_Weight_DinContrastive
from hycoclip.new_models.re_weight_withoutD import HyCoCLIP_Re_Weight_withoutD


# from finetuning.wandb import initialize_wandb_logger 

#Disable Huggingface’s online requests
import os
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


# fmt: off
parser = argparse.ArgumentParser(description=__doc__)

parser.add_argument("--config", help="Path to a .py config file.")
parser.add_argument(
    "--output-dir", default="./output",
    help="Path to a directory to save checkpoints and job logs.",
)
parser.add_argument(
    "--resume", action="store_true",
    help="Whether to resume training from `--output-dir`. This script will find "
    "the last saved checkpoint and resume training. It is user's responsibility "
    "to provide matching config file in `--config`.",
)
parser.add_argument(
    "--checkpoint-period", type=int, default=5000, help="Checkpoint saving period."
)
parser.add_argument(
    "--log-period", type=int, default=100,
    help="Log to stdout/tensorboard periodically (only main process).",
)
parser.add_argument(
    "--diagnostics-period", type=int, default=0,
    help="Run hycoclip.diagnostics on a held-out batch every N iterations and "
    "log to stdout/tensorboard (only main process). This training loop has no "
    "literal epoch boundary (it streams TAR shards indefinitely), so this "
    "period is the closest available stand-in for 'end of every epoch'. "
    "Disabled (0) by default -- opt in explicitly since it adds held-out data "
    "loading and a few extra forward passes. Only applies when the model was "
    "built with use_boxes=True.",
)
parser.add_argument(
    "--diagnostics-tarfiles", default=None,
    help="Glob for held-out TAR shard(s) used by --diagnostics-period. "
    "Defaults to the highest-indexed shard under the training dataset's own "
    "tarfiles directory (HyCoCLIP's data pipeline has no official held-out "
    "split, so this is a pragmatic stand-in, not a guarantee of held-out-ness).",
)
parser.add_argument(
    "--diagnostics-batches", type=int, default=4,
    help="Number of held-out batches to run per diagnostics snapshot.",
)
parser.add_argument(
    "--diagnostics-batch-size", type=int, default=16,
    help="Batch size for held-out diagnostics batches (kept small/independent "
    "of --total-batch-size so diagnostics stay cheap).",
)
parser.add_argument(
    "--num-machines", type=int, default=1,
    help="Number of machines used in distributed training.",
)
parser.add_argument(
    "--num-gpus", type=int, default=0, help="Number of GPUs per machine."
)
parser.add_argument(
    "--machine-rank", type=int, default=0,
    help="Integer in [0, num_machines) to specifying machine ID.",
)
_random_port = random.randint(2000, 19999)
parser.add_argument(
    "--dist-url", default=f"tcp://127.0.0.1:{_random_port}",
    help="URL of the main process in distributed training, it defaults to "
    "localhost for single-machine training.",
)
parser.add_argument(
    "overrides", nargs="...", default=[], help="Config overrides (key-value pairs)."
)
# fmt: on


def main(_A: argparse.Namespace):
    # -------------------------------------------------------------------------
    #   BASIC SETUP FOR TRAINING JOB.
    # -------------------------------------------------------------------------
    # `kill -USR2 <pid>` prints every thread's Python stack to stderr (the job
    # log), e.g. to see where a rank waits during an NCCL hang; py-spy/gdb
    # cannot attach on the compute nodes (ptrace is not permitted).
    faulthandler.register(signal.SIGUSR2, all_threads=True)

    # Create a config object and perform common setup.
    _C = LazyConfig.load(_A.config)
    _C = LazyConfig.apply_overrides(_C, _A.overrides)

    # Initialize WandDB logger
    # wandb = initialize_wandb_logger(_C)

    # Get process rank and world size (assuming distributed is initialized).
    RANK = dist.get_rank()
    WORLD_SIZE = dist.get_world_size()

    if getattr(_C.train, "seed", None) is None:
        _C.train.seed = int(time.time())

    # For reproducibility - refer https://pytorch.org/docs/stable/notes/randomness.html
    random.seed(_C.train.seed + RANK)
    np.random.seed(_C.train.seed + RANK)
    torch.manual_seed(_C.train.seed + RANK)
    torch.backends.cudnn.deterministic = _C.train.cudnn_deterministic
    torch.backends.cudnn.benchmark = _C.train.cudnn_benchmark

    # Create output directory and save config in it.
    output_dir = Path(_A.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    LazyConfig.save(_C, output_dir / "config.yaml")

    # Create a logger for each process which writes to a separate log-file.
    logger.add(output_dir / f"log-rank{RANK}.txt", format="{time} {level} {message}")

    # Print process info, config and args.
    logger.info(f"Rank of current process: {RANK}. World size: {WORLD_SIZE}")
    logger.info(f"RANK {RANK} using random seed: {_C.train.seed + RANK}")
    logger.info(OmegaConf.to_yaml(_C))

    logger.info("Command line args:")
    for arg in vars(_A):
        logger.info(f"{arg:<20}: {getattr(_A, arg)}")

    # -------------------------------------------------------------------------
    #   INSTANTIATE ALL OBJECTS FOR TRAINING.
    # -------------------------------------------------------------------------
    device = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if _A.num_gpus != 0
        else torch.device("cpu")
    )
    dataloader = LazyFactory.build_dataloader(_C)
    tokenizer = Tokenizer()

    model = LazyFactory.build_model(_C, device)

    # Optional torch.compile of the two encoders (train.compile, off by default).
    # nn.Module.compile() compiles in place, so parameter names -- and the
    # checkpoints' state_dict keys -- are unchanged. Done here and not in
    # LazyFactory.build_model because evaluation scripts build models from the
    # same training configs and must not compile.
    compile_cfg = _C.train.get("compile", None)
    if compile_cfg:
        core = model.module if isinstance(model, DistributedDataParallel) else model
        core.text_pad_multiple = compile_cfg.get("text_pad_multiple", None)
        for name in ("visual", "textual"):
            if compile_cfg.get(name, False):
                getattr(core, name).compile()
        logger.info(f"train.compile: {dict(compile_cfg)}")

    use_hierarchies = _C.model.use_hierarchies
    if use_hierarchies:
        use_boxes = True
    else:
        use_boxes = _C.model.use_boxes


    optimizer = LazyFactory.build_optimizer(_C, model)
    scheduler = LazyFactory.build_lr_scheduler(_C, optimizer)
    scaler = amp.GradScaler(enabled=_C.train.amp)

    checkpoint_manager = CheckpointManager(
        _A.output_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    start_iteration = checkpoint_manager.resume(model_only=False) if _A.resume else 0

    # The scheduler's state (incl. its total steps) comes from the checkpoint.
    # If `num_iterations` was raised to extend a run, re-warm the LR from the
    # resume point instead of running the old cosine past its end. Skipped
    # when resuming a run that is already on the extended schedule.
    if start_iteration > 0 and scheduler.tsteps != _C.train.num_iterations:
        rewarm_steps = _C.train.get("rewarm_steps", 2000)
        rewarm_peak = _C.train.get("rewarm_peak_mult", 0.5)
        logger.info(
            f"Extending schedule {scheduler.tsteps} -> {_C.train.num_iterations} steps: "
            f"re-warming from step {start_iteration} over {rewarm_steps} steps "
            f"to {rewarm_peak} x base LR, then cosine to 0."
        )
        scheduler.rewarm(start_iteration, _C.train.num_iterations, rewarm_steps, rewarm_peak)

    # Create an iterator from dataloader to sample batches perpetually.
    dataloader_iter = iter(dataloader)
    timer = Timer(start_iteration + 1, total_iterations=_C.train.num_iterations)

    # Create tensorboard writer, only in main process.
    if dist.is_main_process():
        from torch.utils.tensorboard import SummaryWriter
        tboard = SummaryWriter(log_dir=_A.output_dir)

    # Optional periodic diagnostics (see hycoclip.diagnostics) on a held-out
    # batch. Only meaningful for box-based models (image/image_box/text/
    # text_box entities and their four entailment pairs).
    diag_loader_iter = None
    if _A.diagnostics_period > 0 and dist.is_main_process():
        if not use_boxes:
            logger.warning(
                "--diagnostics-period is set but the model was built with "
                "use_boxes=False; hycoclip.diagnostics requires box entities. "
                "Diagnostics will be skipped."
            )
        else:
            diag_tarfiles = _A.diagnostics_tarfiles
            if diag_tarfiles is None:
                import glob
                tar_dir = os.path.dirname(_C.dataset.tarfiles[0])
                diag_tarfiles = sorted(glob.glob(os.path.join(tar_dir, "*.tar")))[-1]
                logger.warning(
                    f"No --diagnostics-tarfiles given and HyCoCLIP has no "
                    f"official held-out split; defaulting to the "
                    f"highest-indexed shard: {diag_tarfiles}"
                )
            diag_dataset = ImageTextWebDataset(
                tarfiles=diag_tarfiles,
                mapper=GroundedDatasetTarMapper(),  # eval-style transform, no random-resized-crop
                buffer_size=64,
                initial_buffer_size=16,
                seed=_C.train.seed,
            )
            diag_loader = torch.utils.data.DataLoader(
                diag_dataset, batch_size=_A.diagnostics_batch_size, num_workers=0,
                collate_fn=LazyFactory.safe_collate,
            )
            diag_loader_iter = iter(diag_loader)

    # -------------------------------------------------------------------------
    #   TRAINING LOOP
    # -------------------------------------------------------------------------
    for iteration in range(start_iteration + 1, _C.train.num_iterations + 1):
        data_time = time.perf_counter()
        batch = next(dataloader_iter)
        data_time = time.perf_counter() - data_time

        timer.tic()
        optimizer.zero_grad()
        with amp.autocast(enabled=_C.train.amp, device_type=device.type):
            # Get image and text (tokens) from batch and pass through model.


            # `*_tokens` / `hier_inputs` are only in the batch when the workers
            # tokenized it (train.tokenize_in_workers, hycoclip/data/collate.py).
            tokens = batch["text_tokens"] if "text_tokens" in batch else tokenizer(batch["text"])

            if use_hierarchies:
                            
                box_tokens = tokenizer(batch["box_text"])
                # print(f"Outer box token list length: {len(box_tokens)}")
                # print(f"box token shape: {box_tokens[0].shape}")
                text_hierarchy_tokens = [tokenizer(h) for h in batch["text_hierarchy"]]

                # len(box_tokens) = batch / num_gpu = 192
                
                # 192
                # print(f"Outer list length: {len(text_hierarchy_tokens)}")
                # 4
                # print(f"Inner list length: {len(text_hierarchy_tokens[0])}")
                # tensor
                # print(f"Tensor shape: {text_hierarchy_tokens[0][0].shape}")

                # box_tokens shape: 192 x tensor
                # text_hierarchy_tokens shape: 192 x 4 x tensor

                output_dict = model(batch["image"].to(device),
                                    batch["box_image"].to(device),
                                    tokens,
                                    box_tokens,
                                    text_hierarchy_tokens,
                                    batch["scores"].to(device),
                                    step=iteration,
                                    total_steps=_C.train.num_iterations)
            else:

                if "hier_mask" in batch:
                    # HierChainGroundedMapper + HyCoCLIPHierChain: the base box
                    # inputs plus the annotated rows' hierarchy chains.
                    box_tokens = batch["box_text_tokens"] if "box_text_tokens" in batch else tokenizer(batch["box_text"])
                    hier_kwargs = (dict(batch["hier_inputs"]) if "hier_inputs" in batch
                                   else hier_chain_model_inputs(batch, tokenizer))
                    if "box_area_ratio" in batch:
                        # Only served when dataset.mapper.box_area_folder is set.
                        hier_kwargs["box_area_ratio"] = batch["box_area_ratio"]
                    for _k in ("hier_index", "hier_rows", "hier_scores", "hier_pair_mask", "box_area_ratio"):
                        if _k in hier_kwargs:
                            hier_kwargs[_k] = hier_kwargs[_k].to(device)
                    output_dict = model(batch["image"].to(device),
                                        batch["box_image"].to(device),
                                        tokens,
                                        box_tokens,
                                        step=iteration,
                                        total_steps=_C.train.num_iterations,
                                        **hier_kwargs)
                elif use_boxes:
                    box_tokens = batch["box_text_tokens"] if "box_text_tokens" in batch else tokenizer(batch["box_text"])
                    output_dict = model(batch["image"].to(device),
                                        batch["box_image"].to(device),
                                        tokens,
                                        box_tokens,
                                        step=iteration,
                                        total_steps=_C.train.num_iterations)
                else:
                    output_dict = model(batch["image"].to(device), tokens)

            loss = output_dict["loss"]

        # Every-step finite check, purely local to this rank -- no new
        # collective added to the per-iteration hot path. A lone rank
        # exiting here while others proceed to scaler.scale(loss).backward()
        # (DDP's gradient all-reduce) could hang the group on that later
        # collective instead of exiting cleanly; deliberately not
        # cross-rank-coordinated to avoid adding distributed communication
        # to a training loop that had none here before.
        if not torch.isfinite(loss).item():
            model_module = model.module if isinstance(model, DistributedDataParallel) else model
            dump = {
                "iteration": iteration,
                "rank": RANK,
                "loss": loss.item(),
                "per_term_losses": {
                    k: (v.item() if torch.is_tensor(v) else v)
                    for k, v in output_dict["logging"].items()
                },
                "curv": model_module.curv.exp().item(),
            }
            if use_boxes:
                was_training = model_module.training
                model_module.eval()
                try:
                    with torch.no_grad():
                        diag_summary, _ = diagnostics.run_diagnostics(
                            model_module, [batch], tokenizer, device,
                            entail_weight=_C.model.entail_weight, cfg=model_module.entailment_cfg,
                            seed=_C.train.seed, step=iteration, total_steps=_C.train.num_iterations,
                        )
                    dump["entities"] = diag_summary["entities"]  # includes rho percentiles per entity
                    dump["global"] = diag_summary["global"]  # includes domain_floor_hits/floor_total when applicable
                except Exception as e:
                    dump["diagnostics_error"] = repr(e)
                if was_training:
                    model_module.train()
            dump_path = output_dir / f"nan_dump_iter{iteration}_rank{RANK}.json"
            with open(dump_path, "w") as f:
                json.dump(dump, f, indent=2, default=str)
            logger.error(
                f"Non-finite total loss detected at iteration {iteration} on rank {RANK}. "
                f"Dumped diagnostics to {dump_path}. Exiting rather than training on through NaN/Inf."
            )
            raise SystemExit(1)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        timer.toc()

        # Log statistics to terminal and tensorboard.
        if iteration % _A.log_period == 0:
            timer_stats = (
                f"Iter {timer.iteration} | Time (sec): {data_time:.3f} data, "
                f"{timer.deltas[-1]:.3f} model | ETA: {timer.eta_hhmm}"
            )

            log_str = f"{timer_stats} [GPU {dist.gpu_mem_usage()} MB]"
            for key, value in output_dict["logging"].items():
                log_str += f" [{key} {value:.3f}]"

            logger.info(log_str)
            # Log metrics to wandb.
            # wandb.log(output_dict["logging"])

            if dist.is_main_process():
                tboard.add_scalar("lr", scheduler.get_last_lr()[0], iteration)
                tboard.add_scalar("amp_scale", scaler.get_scale(), iteration)
                for name, _loss in output_dict["logging"].items():
                    tboard.add_scalar(f"train/{name}", _loss, iteration)

        # Save checkpoint to disk.
        if iteration % _A.checkpoint_period == 0 and dist.is_main_process():
            checkpoint_manager.step(iteration)

        # Run entailment-cone diagnostics on a held-out batch. Stands in for
        # "end of every epoch" in this iteration-based streaming loop.
        if diag_loader_iter is not None and iteration % _A.diagnostics_period == 0:
            diag_model = model.module if isinstance(model, DistributedDataParallel) else model
            was_training = diag_model.training
            diag_model.eval()
            diag_batches = [next(diag_loader_iter) for _ in range(_A.diagnostics_batches)]
            # cfg/step/total_steps must be the model's REAL entailment_cfg
            # and the actual training position -- omitting them silently
            # falls back to run_diagnostics' default (meru, step=0), which
            # never evaluates domain floor_hits/theta_max at all for a
            # domain arm, and evaluates a meru arm's own theta_max schedule
            # frozen at its step-0 value regardless of how far training has
            # actually progressed.
            summary, _ = diagnostics.run_diagnostics(
                diag_model, diag_batches, tokenizer, device,
                entail_weight=_C.model.entail_weight, cfg=diag_model.entailment_cfg,
                seed=_C.train.seed, step=iteration, total_steps=_C.train.num_iterations,
            )
            if was_training:
                diag_model.train()

            if diag_model.entailment_cfg.aperture.mode == "domain":
                floor_hits = summary["global"].get("domain_floor_hits", 0)
                floor_total = summary["global"].get("domain_floor_total", 0)
                if floor_hits > 0:
                    logger.error(
                        f"[domain floor] iteration {iteration}: floor_hits={floor_hits}/{floor_total} "
                        f"(expected 0 on real data -- see hycoclip.losses.aperture's domain branch)"
                    )
                else:
                    logger.info(f"[domain floor] iteration {iteration}: floor_hits=0/{floor_total} OK")

            for name, stats in summary["entities"].items():
                for key, value in stats.items():
                    tboard.add_scalar(f"diagnostics/{name}/{key}", value, iteration)
            for name, stats in summary["pairs"].items():
                for key, value in stats.items():
                    if isinstance(value, (int, float)):
                        tboard.add_scalar(f"diagnostics/{name}/{key}", value, iteration)
            for key, value in summary["global"].items():
                if value is not None:
                    tboard.add_scalar(f"diagnostics/global/{key}", value, iteration)

    # Save the final checkpoint.
    if dist.is_main_process():
        checkpoint_manager.final_step()
        # Finish the run and upload any remaining data.
        # wandb.finish()

if __name__ == "__main__":
    _A = parser.parse_args()
    if _A.num_gpus == 0:
        main(_A)
    else:
        # This will launch `main` and set appropriate CUDA device (GPU ID) as
        # per process (accessed in the beginning of `main`).
        # cmd = 'scontrol show hostnames ' + os.getenv('SLURM_JOB_NODELIST')
        # stdout = subprocess.check_output(cmd.split())
        # host_name = stdout.decode().splitlines()[0]
        # logger.info(f"Host name: {host_name}")
        # dist_url = f'tcp://{host_name}:{_random_port}'
        # logger.info(f"Distributed URL: {dist_url}")
        
        hostname = socket.gethostname()
        IPAddr = socket.gethostbyname(hostname)

        dist_url = f"tcp://{IPAddr}:{_random_port}"

        dist.launch(
            main,
            num_machines=_A.num_machines,
            num_gpus_per_machine=_A.num_gpus,
            machine_rank=_A.machine_rank,
            dist_url=dist_url,
            args=(_A,),
        )
