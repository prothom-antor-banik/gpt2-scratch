import math

from ..config import Config


class Lr_Scheduler:
  def __init__(self):
    self.config = Config()
    self.max_lr = self.config.max_lr
    self.min_lr = self.config.min_lr
    self.warmup_iteration = self.config.warmup_iteration
    self.decay_iteration = self.config.decay_iteration

  def cosine_lr(self, iteration: int) -> float:
    if iteration <= self.warmup_iteration:
      return self.max_lr * (iteration / self.warmup_iteration)
    elif iteration >= (self.warmup_iteration + self.decay_iteration):
      return self.min_lr
    else:
      return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * (iteration - self.warmup_iteration) / self.decay_iteration))