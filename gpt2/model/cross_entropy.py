import torch


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mx = logits.max(dim=-1, keepdim=True)
    logits_exp_sum = (logits - mx.values).exp().sum(dim=-1, keepdim=True)
    loss = mx.values - logits + torch.log(logits_exp_sum)
    loss = loss.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    loss = loss.mean()
    return loss