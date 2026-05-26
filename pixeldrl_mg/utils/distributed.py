"""Distributed training helpers — safe to import even when not using DDP."""
from __future__ import annotations

import os

import torch
import torch.distributed as dist


def is_dist_available_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_available_and_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_dist_available_and_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def maybe_init_distributed() -> int:
    """Initialise the default process group from torchrun env vars; return local rank."""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return local_rank


def cleanup_distributed() -> None:
    if is_dist_available_and_initialized():
        dist.destroy_process_group()
