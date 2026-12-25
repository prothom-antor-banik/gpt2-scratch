import torch
import torch.nn as nn

from .attention import MHA
from .feed_forward import FFN
from .layer_norm import LayerNorm


class Block(nn.Module):
  def __init__(self):
    super().__init__()
    self.mha = MHA()
    self.ln1 = LayerNorm()
    self.ffn = FFN()
    self.ln2 = LayerNorm()

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    res = input + self.mha(self.ln1(input))
    res = res + self.ffn(self.ln2(res))
    return res