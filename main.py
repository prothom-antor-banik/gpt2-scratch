import os

from gpt2.config import MODEL_DIR, DATASET_DIR, VIS_DIR, dataset_file, train_file, val_file, test_file
from gpt2.data.preprocessing import clean_raw_dataset, split_dataset
from gpt2.evaluation.evaluate import evaluate
from gpt2.training.trainer import Train


def main():
  rank = int(os.environ.get("RANK", 0))
  local_rank = int(os.environ.get("LOCAL_RANK", 0))

  for directory in (MODEL_DIR, DATASET_DIR, VIS_DIR):
    os.makedirs(directory, exist_ok=True)

  if rank == 0 and not (
      os.path.exists(train_file)
      and os.path.exists(val_file)
      and os.path.exists(test_file)
  ):
    clean_raw_dataset(dataset_file)
    split_dataset(dataset_file, train_file, val_file, test_file)

  Train(train_file, val_file)

  if rank == 0:
    evaluate(local_rank)


if __name__ == "__main__":
  main()