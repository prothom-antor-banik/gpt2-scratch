import os


class Config:
  def __init__(self):
    self.batch_size = 8     # batch size
    self.vocab_size = 50257 # vocabulary
    self.seq_len = 1024     # context length
    self.d_model = 768      # model dimension
    self.n_head = 12        # number of attention head
    self.n_layer = 12       # layers
    self.beta1 = 0.9
    self.beta2 = 0.95
    self.eps = 1e-8
    self.dropout_rate = 0.1
    self.min_lr = 5e-6
    self.max_lr = 3e-5
    self.weight_decay = 1e-1
    self.gradient_accumulation_steps = 16
    self.max_iteration = 40000
    self.warmup_iteration = 2000 # 5% for warmup
    self.decay_iteration = 34000 # 85% for cosine decay
    self.log_iteration = 100
    self.classes = 3 # 0 = negative, 1 = neutral, 2 = positive


compile_model = True
load_model    = False  # resume from current_model_path

# On Kaggle: GPT2_BASE_DIR=/kaggle/working
BASE_DIR = os.environ.get("GPT2_BASE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_DIR   = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
VIS_DIR     = os.path.join(BASE_DIR, "visualizations")

current_model_path = os.path.join(MODEL_DIR, "current_model_weights.pth")
best_model_path    = os.path.join(MODEL_DIR, "best_model_weights.pth")

dataset_file = os.path.join(DATASET_DIR, "sentiment.csv")
train_file   = os.path.join(DATASET_DIR, "train.csv")
test_file    = os.path.join(DATASET_DIR, "test.csv")
val_file     = os.path.join(DATASET_DIR, "validation.csv")

CLASS_NAMES = ["Negative", "Neutral", "Positive"]