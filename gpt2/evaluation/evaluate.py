import torch

from ..config import best_model_path, test_file
from ..model import Model
from ..utils.checkpoint import load_model_weights
from ..visualization.plots import (
  plot_loss_curves,
  plot_learning_rate,
  plot_sentiment_distribution,
  plot_confusion_matrix,
  plot_classification_metrics,
)
from .estimator import LossEstimator


def evaluate(local_rank: int = 0):
  device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
  model = Model().to(device)
  model, _, _, _, history = load_model_weights(best_model_path, model, device, optimizer=None)

  test_estimator = LossEstimator(
      model=model,
      raw_model=model,
      file_name=test_file,
      device=device,
      ddp=False,
      rank=0,
      world_size=1
  )

  y_true, y_pred = test_estimator.prediction()

  plot_loss_curves(history)
  plot_learning_rate()
  plot_sentiment_distribution()
  plot_confusion_matrix(y_true, y_pred)
  plot_classification_metrics(y_true, y_pred)