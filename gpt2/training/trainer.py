import contextlib
import os

import torch
from torch.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import Config, compile_model, load_model, current_model_path, best_model_path
from ..data.loader import DataBatch
from ..evaluation.estimator import LossEstimator
from ..model import Model
from ..utils.checkpoint import save_model_weights, load_model_weights
from ..utils.distributed import setup_ddp, destroy_ddp
from .lr_scheduler import Lr_Scheduler


def Train(train_file: str, val_file: str):
  ddp, rank, local_rank, world_size, device = setup_ddp()
  is_main = (rank == 0)

  device_type = device.type
  # dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
  dtype = torch.float16

  if is_main:
    print(f"using ddp={ddp}, world_size={world_size}, device={device}, dtype={dtype}")

  resume = load_model and os.path.exists(current_model_path)
  raw_model = Model().load_GPT_2_small().to(device) if not resume else Model().to(device)
  optimizer = raw_model.get_optimizer()
  best_loss = float('inf')
  iteration = 0

  history = {
    "steps": [],
    "train_loss": [],
    "val_loss": [],
  }

  if resume:
    raw_model, optimizer, iteration, best_loss, history = load_model_weights(current_model_path, raw_model, device, optimizer)

  model = DDP(raw_model, device_ids=[local_rank]) if ddp else raw_model

  if compile_model:
    model = torch.compile(model)

  scaler = GradScaler("cuda", enabled=(dtype == torch.float16 and device_type == "cuda"))
  train_batch = DataBatch(train_file, ddp=ddp, rank=rank, world_size=world_size, shuffle=True)

  config = Config()
  lr_scheduler = Lr_Scheduler()
  val_estimator = LossEstimator(model, raw_model, val_file, device, ddp, rank, world_size)

  while True:
    for param_group in optimizer.param_groups:
      lr = lr_scheduler.cosine_lr(iteration + 1)
      param_group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)

    train_loss = 0.0
    for micro_step in range(config.gradient_accumulation_steps):
      batch = train_batch()
      X = batch[0].to(device, non_blocking=True)
      Y = batch[1].to(device, non_blocking=True)
      L = batch[2].to(device, non_blocking=True)

      sync_ctx = (
        model.no_sync()
        if (ddp and micro_step < config.gradient_accumulation_steps - 1)
        else contextlib.nullcontext()
      )

      with sync_ctx:
        with autocast(device_type=device_type, dtype=dtype, enabled=(device_type == "cuda")):
          logits = model(X, L)
          loss = raw_model.ce_loss(logits, Y)
          loss = loss / config.gradient_accumulation_steps
          train_loss += loss.item()

        scaler.scale(loss).backward()
      del X, Y, logits, loss, batch

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if iteration % config.log_iteration == 0:
      val_loss = val_estimator()
      if is_main:
        print(f"iteration: {iteration}, train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}")

        history["steps"].append(iteration)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        checkpoint = {
          "model": raw_model.state_dict(),
          "optimizer": optimizer.state_dict(),
          "iteration": iteration,
          "best_loss": best_loss,
          "history": history,
        }
        if val_loss < best_loss:
          best_loss = val_loss
          checkpoint["best_loss"] = best_loss
          save_model_weights(best_model_path, checkpoint)
        save_model_weights(current_model_path, checkpoint)

    iteration += 1

    if iteration >= config.max_iteration:
      break

  destroy_ddp(ddp)
  return model