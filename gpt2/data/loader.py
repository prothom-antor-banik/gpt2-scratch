import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..config import Config
from .dataset import DataSet


class DataBatch:
  def __init__(self, file_name: str, ddp:bool=False, rank:int=0, world_size:int=1, shuffle:bool=True):
    self.file_name = file_name
    self.ddp = ddp
    self.rank = rank
    self.world_size = world_size
    self.shuffle = shuffle
    self.epoch = 0
    self.sampler = None
    self.dataset = self.get_dataset_from_csv()
    self.dataloader = self.get_dataLoader()
    self.iterator = iter(self.dataloader)

  def get_dataset_from_csv(self):
    df = pd.read_csv(self.file_name, encoding="utf-8")
    text = df["text"].tolist()
    label = df["label"].tolist()
    dataset = DataSet(text, label)
    return dataset

  @staticmethod
  def Collate_fn(batch: list):
    x , y, l = [], [], []
    max_token_len = max(len(item[0]) for item in batch)

    for tokens, label in batch:
      x.append(tokens + [220] * (max_token_len - len(tokens)))
      y.append(label)
      l.append(len(tokens))
    return (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long), torch.tensor(l, dtype=torch.long))

  def get_dataLoader(self):
    if self.ddp:
      self.sampler = DistributedSampler(
          self.dataset,
          num_replicas=self.world_size,
          rank=self.rank,
          shuffle=self.shuffle,
          drop_last=False,
      )
      self.sampler.set_epoch(self.epoch)

    return DataLoader(
        self.dataset,
        batch_size=Config().batch_size,
        shuffle=(self.sampler is None and self.shuffle),
        sampler=self.sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=self.Collate_fn
    )

  def __len__(self):
    return len(self.dataloader)

  def __call__(self):
    try:
      batch = next(self.iterator)
    except StopIteration:
      if self.sampler:
        self.epoch += 1
        self.sampler.set_epoch(self.epoch)
      self.iterator = iter(self.dataloader)
      batch = next(self.iterator)
    return batch