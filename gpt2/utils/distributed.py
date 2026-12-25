import os

import torch
import torch.distributed as dist


def setup_ddp():
  if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(backend="nccl", device_id=device)
    ddp = True
  else:
    rank, local_rank, world_size = 0, 0, 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ddp = False
  return ddp, rank, local_rank, world_size, device


def destroy_ddp(ddp: bool):
  if ddp and dist.is_initialized():
    dist.destroy_process_group()