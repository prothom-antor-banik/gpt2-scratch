import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from .softmax import softmax


class MHA(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = Config()
    self.B = self.config.batch_size
    self.T = self.config.seq_len
    self.C = self.config.d_model
    self.H = self.config.n_head
    self.Dh = self.C // self.H
    self.L = self.config.n_layer

    self.has_flash_attn = hasattr(F, "scaled_dot_product_attention")

    # parameters
    self.attn_weight = nn.Parameter(torch.randn(self.C, 3*self.C) * 0.02)
    self.attn_bias = nn.Parameter(torch.zeros(3*self.C))
    self.out = nn.Parameter(torch.randn(self.C, self.C) * (0.02 / (2 * self.L) ** 0.5))
    self.out_bias = nn.Parameter(torch.zeros(self.C))

    # dropout
    self.attn_dropout = nn.Dropout(self.config.dropout_rate)
    self.out_dropout = nn.Dropout(self.config.dropout_rate)

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    B, T, C = input.shape

    query, key, value = self.attn_weight.split(self.C, dim=-1)
    query_bias, key_bias , value_bias = self.attn_bias.split(self.C, dim=-1)

    K = input @ key + key_bias
    Q = input @ query + query_bias
    V = input @ value + value_bias

    K = K.reshape(B, T, self.H, self.Dh).transpose(1, 2)
    Q = Q.reshape(B, T, self.H, self.Dh).transpose(1, 2)
    V = V.reshape(B, T, self.H, self.Dh).transpose(1, 2)

    if self.has_flash_attn:
      attn = F.scaled_dot_product_attention(Q, K, V,
                                    attn_mask=None,
                                    dropout_p=self.config.dropout_rate if self.training else 0.0,
                                    is_causal=True)

    else:
      tri = torch.where(
        torch.triu(torch.ones((T, T), dtype=torch.bool, device=input.device), diagonal=1),
        torch.tensor(float("-inf"), device=input.device),
        torch.tensor(0.0, device=input.device),
      )

      score = (Q @ K.transpose(-1, -2)) / (self.Dh ** 0.5)
      attn = softmax(score + tri)
      attn = self.attn_dropout(attn) @ V

    attn = attn.transpose(1, 2).reshape(B, T, C)

    res = attn @ self.out + self.out_bias
    res = self.out_dropout(res)

    return res