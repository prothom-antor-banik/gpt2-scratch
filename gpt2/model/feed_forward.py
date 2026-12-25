import torch
import torch.nn as nn

from ..config import Config


class FFN(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = Config()
    self.B = self.config.batch_size
    self.T = self.config.seq_len
    self.C = self.config.d_model
    self.L = self.config.n_layer

    # parameters
    self.w1 = nn.Parameter(torch.randn(self.C, 4 * self.C) * 0.02)
    self.w2 = nn.Parameter(torch.randn(4 * self.C, self.C) * (0.02 / (2 * self.L) ** 0.5))
    self.w1_bias = nn.Parameter(torch.zeros(4 * self.C))
    self.w2_bias = nn.Parameter(torch.zeros(self.C))

    # dropout
    self.dropout = nn.Dropout(self.config.dropout_rate)

  @staticmethod
  def GELU(input: torch.Tensor) -> torch.Tensor: # using the approximation
    res = 0.5 * input * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (input + 0.044715 * input ** 3)))
    return res

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    up = input @ self.w1 + self.w1_bias
    act = self.GELU(up)
    res = act @ self.w2 + self.w2_bias
    res = self.dropout(res)
    return res