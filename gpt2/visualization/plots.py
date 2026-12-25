import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score

from ..config import Config, CLASS_NAMES, VIS_DIR, train_file, val_file, test_file
from ..training.lr_scheduler import Lr_Schedular

sns.set_theme(style="whitegrid", context="notebook")


# Training vs Validation Loss
def plot_loss_curves(history, save=True):
  steps = history["steps"]
  train_loss = history["train_loss"]
  val_loss = history["val_loss"]

  fig, ax = plt.subplots(figsize=(10, 6))

  ax.plot(steps, train_loss, label="Training Loss", linewidth=2, color="blue")
  ax.plot(steps, val_loss, label="Validation Loss", linewidth=2, color="orange", marker="o", markersize=3)

  best_idx = np.argmin(val_loss)
  ax.scatter(steps[best_idx], val_loss[best_idx], color="green", s=100, zorder=5, label=f"Best Validation Loss: {val_loss[best_idx]:.4f}")

  ax.set_title("Training vs Validation Loss", fontsize=16)
  ax.set_xlabel("Training Iterations")
  ax.set_ylabel("Cross Entropy Loss")

  ax.legend()
  fig.tight_layout()

  if save:
    fig.savefig(f"{VIS_DIR}/training_validation_loss.png", dpi=300, bbox_inches="tight")

  plt.show()
  plt.close(fig)


# Learning Rate Scheduler
def plot_learning_rate(save=True):
  config = Config()
  scheduler = Lr_Schedular()

  steps = np.arange(0, config.max_iteration + 1, 20)
  learning_rates = [scheduler.cosine_lr(step) for step in steps]

  fig, ax = plt.subplots(figsize=(10, 6))
  ax.plot(steps, learning_rates, color="purple", linewidth=2)

  ax.set_title("Cosine Learning Rate Schedule", fontsize=16)
  ax.set_xlabel("Training Iterations")
  ax.set_ylabel("Learning Rate")
  ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
  ax.grid(True, alpha=0.3)
  fig.tight_layout()

  if save:
    fig.savefig(f"{VIS_DIR}/learning_rate_schedule.png", dpi=300, bbox_inches="tight")

  plt.show()
  plt.close(fig)


# Sentiment Distribution
def plot_sentiment_distribution(save=True):
  train_labels = pd.read_csv(train_file, encoding="utf-8")["label"].to_numpy()
  val_labels = pd.read_csv(val_file, encoding="utf-8")["label"].to_numpy()
  test_labels = pd.read_csv(test_file, encoding="utf-8")["label"].to_numpy()

  datasets = {
    "Training": np.asarray(train_labels),
    "Validation": np.asarray(val_labels),
    "Test": np.asarray(test_labels),
  }

  counts = np.zeros((3, len(CLASS_NAMES)), dtype=int)

  for i, labels in enumerate(datasets.values()):
    for class_id in range(len(CLASS_NAMES)):
      counts[i, class_id] = np.sum(labels == class_id)

  x = np.arange(len(CLASS_NAMES))
  width = 0.25

  fig, ax = plt.subplots(figsize=(10, 6))

  for i, (dataset_name, color) in enumerate(zip(datasets.keys(), ["blue", "yellow", "green"])):
    bars = ax.bar(x + (i - 1) * width, counts[i], width, label=dataset_name, color=color)
    ax.bar_label(bars, padding=3, fontsize=8)

  ax.set_title("Sentiment Distribution Across Dataset Splits", fontsize=16)
  ax.set_xlabel("Sentiment Class")
  ax.set_ylabel("Number of Samples")
  ax.set_xticks(x)
  ax.set_xticklabels(CLASS_NAMES)
  ax.legend()
  fig.tight_layout()

  if save:
    fig.savefig(f"{VIS_DIR}/sentiment_distribution.png", dpi=300, bbox_inches="tight")

  plt.show()
  plt.close(fig)


# Confusion Matrix
def plot_confusion_matrix(y_true, y_pred, save=True):
  cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))

  fig, ax = plt.subplots(figsize=(8, 6))

  sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, linewidths=0.5, cbar=True, ax=ax)

  ax.set_title("Sentiment Classification Confusion Matrix", fontsize=16)
  ax.set_xlabel("Predicted Sentiment")
  ax.set_ylabel("Actual Sentiment")
  fig.tight_layout()

  if save:
    fig.savefig(f"{VIS_DIR}/confusion_matrix.png", dpi=300, bbox_inches="tight")

  plt.show()
  plt.close(fig)


# Classification Performance Metrics
def plot_classification_metrics(y_true, y_pred, save=True):
  report = classification_report(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)), target_names=CLASS_NAMES, output_dict=True, zero_division=0)

  metrics = ["precision", "recall", "f1-score"]

  values = np.array([[report[class_name][metric] for metric in metrics] for class_name in CLASS_NAMES])

  x = np.arange(len(CLASS_NAMES))
  width = 0.25

  fig, ax = plt.subplots(figsize=(10, 6))
  colors = ["blue", "orange", "green"]

  for i, metric in enumerate(metrics):
    bars = ax.bar(x + (i - 1) * width, values[:, i], width, label=metric.capitalize(), color=colors[i])
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

  accuracy = accuracy_score(y_true, y_pred)
  macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

  ax.set_title("Classification Performance by Sentiment Class", fontsize=16)
  ax.set_xlabel("Sentiment Class")
  ax.set_ylabel("Score")
  ax.set_ylim(0, 1.15)
  ax.set_xticks(x)
  ax.set_xticklabels(CLASS_NAMES)
  ax.legend(loc="lower right")
  ax.text(0.02, 0.97, f"Accuracy: {accuracy:.4f}\nMacro F1: {macro_f1:.4f}",
          transform=ax.transAxes, verticalalignment="top",
          bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
  fig.tight_layout()

  if save:
    fig.savefig(f"{VIS_DIR}/classification_metrics.png", dpi=300, bbox_inches="tight")

  plt.show()
  plt.close(fig)

  print("\nClassification Report:")
  print(classification_report(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)), target_names=CLASS_NAMES, zero_division=0))