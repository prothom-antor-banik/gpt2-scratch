import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.amp import autocast

from ..data.loader import DataBatch
from ..model import Model


class LossEstimator:
  def __init__(self, model: nn.Module, raw_model: Model, file_name: str, device: torch.device, ddp: bool, rank: int, world_size: int):
    self.model = model
    self.raw_model = raw_model
    self.ddp = ddp
    self.device = device
    self.batch_iterator = DataBatch(file_name, ddp, rank, world_size, shuffle=False)
    self.n_batch = len(self.batch_iterator)

  @torch.no_grad()
  def prediction(self): # only called by rank 0
    self.model.eval()
    y_pred = []
    y_true = []

    for _ in range(self.n_batch):
      batch = self.batch_iterator()
      X = batch[0].to(self.device, non_blocking=True)
      Y = batch[1].to(self.device, non_blocking=True)
      L = batch[2].to(self.device, non_blocking=True)

      with autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
        logits = self.model(X, L)
        pred = torch.argmax(logits, dim=-1)
      y_pred.extend(pred.tolist())
      y_true.extend(Y.tolist())

    self.model.train()
    return np.asarray(y_true), np.asarray(y_pred)

  @torch.no_grad()
  def __call__(self):
    self.model.eval()

    local_loss = 0.0
    local_batches = 0.0
    for _ in range(self.n_batch):
      batch = self.batch_iterator()
      X = batch[0].to(self.device, non_blocking=True)
      Y = batch[1].to(self.device, non_blocking=True)
      L = batch[2].to(self.device, non_blocking=True)

      with autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
        logits = self.model(X, L)
        loss = self.raw_model.ce_loss(logits, Y)
      local_loss += loss.item() * Y.size(0)
      local_batches += Y.size(0)

    stats = torch.tensor([local_loss, local_batches], dtype=torch.float64, device=self.device)
    if self.ddp:
      dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    self.model.train()
    return (stats[0] / stats[1].clamp_min(1.0)).item()