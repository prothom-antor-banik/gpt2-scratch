import tiktoken
from torch.utils.data import Dataset

from ..config import Config


class DataSet(Dataset):
  def __init__(self, text: list, label: list):
    self.text = text
    self.label = label
    self.tokenizer = tiktoken.get_encoding("gpt2")

  def __len__(self):
    return len(self.text)

  def __getitem__(self, index: int):
    x = self.tokenizer.encode(str(self.text[index]))
    x = x[:Config().seq_len]
    y = int(self.label[index])

    return (x, y)