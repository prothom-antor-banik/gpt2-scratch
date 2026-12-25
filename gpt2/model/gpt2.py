import torch
import torch.nn as nn
from transformers import GPT2Model

from ..config import Config
from .block import Block
from .layer_norm import LayerNorm
from .cross_entropy import cross_entropy


class Model(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = Config()
    self.B = self.config.batch_size
    self.T = self.config.seq_len
    self.C = self.config.d_model
    self.V = self.config.vocab_size
    self.CL = self.config.classes

    self.blocks = nn.ModuleList([Block() for _ in range(self.config.n_layer)])
    self.ln = LayerNorm()

    # parameters
    self.emb = nn.Parameter(torch.randn(self.V, self.C) * 0.02) # embedding table
    self.pos = nn.Parameter(torch.randn(self.T, self.C) * 0.02) # positional encoding
    self.head = nn.Parameter(torch.randn(self.C, self.CL) * 0.02)
    self.head_bias = nn.Parameter(torch.zeros(self.CL))

    # dropout
    self.dropout = nn.Dropout(self.config.dropout_rate)

  # custom optimizer
  def get_optimizer(self):
    param_with_decay = [param for param in self.parameters() if param.dim() >= 2]
    param_without_decay = [param for param in self.parameters() if param.dim() < 2]

    optimizer = torch.optim.AdamW(params=[{"params": param_with_decay, "weight_decay": self.config.weight_decay},
                                          {"params": param_without_decay, "weight_decay": 0.0}],
                                  lr=self.config.max_lr,
                                  betas=(self.config.beta1, self.config.beta2),
                                  eps=self.config.eps
                                  )
    return optimizer

  # loading pre-trained model
  def load_GPT_2_small(self):
    model_weights = self.state_dict()

    gpt2 = GPT2Model.from_pretrained("gpt2")
    gpt2_weights = gpt2.state_dict()

    model_weights["emb"].copy_(gpt2_weights["wte.weight"])
    model_weights["pos"].copy_(gpt2_weights["wpe.weight"])
    model_weights["ln.gamma"].copy_(gpt2_weights["ln_f.weight"])
    model_weights["ln.beta"].copy_(gpt2_weights["ln_f.bias"])

    weight_map = {
      "mha.attn_weight": "attn.c_attn.weight",
      "mha.attn_bias"  : "attn.c_attn.bias",
      "mha.out"        : "attn.c_proj.weight",
      "mha.out_bias"   : "attn.c_proj.bias",
      "ffn.w1"         : "mlp.c_fc.weight",
      "ffn.w1_bias"    : "mlp.c_fc.bias",
      "ffn.w2"         : "mlp.c_proj.weight",
      "ffn.w2_bias"    : "mlp.c_proj.bias",
      "ln1.gamma"      : "ln_1.weight",
      "ln1.beta"       : "ln_1.bias",
      "ln2.gamma"      : "ln_2.weight",
      "ln2.beta"       : "ln_2.bias",
    }

    for i in range(self.config.n_layer):
      for key, value in weight_map.items():
        model_weights[f"blocks.{i}.{key}"].copy_(gpt2_weights[f"h.{i}.{value}"])

    del gpt2, gpt2_weights
    return self

  # forward
  def forward(self, input: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    _, T = input.shape
    input_emb = self.dropout(self.emb[input] + self.pos[:T]) # embedding
    res = input_emb
    for block in self.blocks:
      res = block(res)
    norm = self.ln(res)
    norm = norm[torch.arange(input.size(0), device=input.device), lengths - 1]
    logits = norm @ self.head + self.head_bias # final linear layer
    return logits

  # Calculate loss
  def ce_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = cross_entropy(logits, target)
    return loss