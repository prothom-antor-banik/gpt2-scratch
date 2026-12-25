import torch


def softmax(input: torch.Tensor) -> torch.Tensor:
    mx = input.max(dim=-1, keepdim=True).values
    exp = (input - mx).exp()
    exp_sum = exp.sum(dim=-1, keepdim=True)
    res = exp / exp_sum
    return res