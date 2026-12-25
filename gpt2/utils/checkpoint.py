import torch

from ..model import Model


def save_model_weights(path: str, checkpoint: dict):
  torch.save(checkpoint, path)
  print(f"Model weights are saved to: {path}")


def load_model_weights(path: str, model: Model, device: torch.device, optimizer=None):
  checkpoint = torch.load(path, map_location=device)
  state_dict = checkpoint["model"]

  cleaned_state_dict = {
    k.removeprefix("_orig_mod.").removeprefix("module."): v
    for k, v in state_dict.items()
  }
  model.load_state_dict(cleaned_state_dict)

  if optimizer is not None:
    optimizer.load_state_dict(checkpoint["optimizer"])

  print(f"Checkpoint loaded from: {path}")
  return model, optimizer, checkpoint["iteration"], checkpoint["best_loss"], checkpoint["history"]