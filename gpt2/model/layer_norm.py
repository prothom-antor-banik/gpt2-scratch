import torch
import torch.nn as nn

from ..config import Config


class LayerNorm(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = Config()
    self.B = self.config.batch_size
    self.T = self.config.seq_len
    self.C = self.config.d_model
    self.eps = 1e-5

    # parameters
    self.gamma = nn.Parameter(torch.ones(self.C))
    self.beta = nn.Parameter(torch.zeros(self.C))

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    mean = input.mean(dim=-1, keepdim=True)
    var = input.var(dim=-1, keepdim=True, unbiased=False)

    normalized = (input - mean) / torch.sqrt(var + self.eps)
    norm = self.gamma * normalized + self.beta

    return norm