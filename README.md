# GPT-2 Sentiment Classification

A tweet sentiment classification model built using **GPT-2 Small (124M parameters)**. The Transformer architecture is implemented from scratch in PyTorch, initialized with pretrained GPT-2 weights, and fine-tuned on the [Sentiment140 dataset](https://www.kaggle.com/datasets/kazanova/sentiment140) using Distributed Data Parallel (DDP).

The model uses a **three-class classification head** (Negative, Neutral, Positive). However, the original Sentiment140 training dataset contains only negative and positive tweets, with `no neutral` examples.

## Dataset

The project uses the Sentiment140 dataset containing 1.6 million tweets.

The dataset is shuffled and divided into training, validation, and test sets using an 80/10/10 stratified split.

| Split      | Negative | Positive |     Total |
| ---------- | -------: | -------: | --------: |
| Training   |  640,000 |  640,000 | 1,280,000 |
| Validation |   80,000 |   80,000 |   160,000 |
| Test       |   80,000 |   80,000 |   160,000 |

**Note:** Although the model has three output classes, the dataset contains no neutral training examples. Consequently, the model is effectively trained on binary sentiment data.

![Sentiment distribution](visualizations/sentiment_distribution.png)

## Model and training setup

The project implements GPT-2 Small from scratch using PyTorch, including:

- Token embeddings and learned positional embeddings
- Multi-head causal self-attention
- Feed-forward networks
- Layer normalization
- Cross-entropy loss
- Residual connections
- A custom classification head

The Transformer is initialized using pretrained GPT-2 Small weights. A classification head is added and trained from scratch to produce three sentiment logits.

**Classification strategy:** The hidden representation of the last token in each tweet is used for sentiment classification.

| Hyperparameter              | Value                        |
| :-------------------------- | :--------------------------- |
| Architecture                | GPT-2 Small                  |
| Transformer layers          | 12                           |
| Attention heads             | 12                           |
| Model dimension             | 768                          |
| Context length              | 1,024 tokens                 |
| Dropout                     | 0.1                          |
| Optimizer                   | AdamW                        |
| Weight decay                | 0.1                          |
| Maximum learning rate       | 3e-5                         |
| Minimum learning rate       | 5e-6                         |
| Learning rate scheduler     | Linear warmup + cosine decay |
| Warmup iterations           | 2,000                        |
| Gradient accumulation steps | 16                           |
| Batch size per GPU          | 8                            |
| Effective batch size        | 256 (2 GPUs)                 |
| Gradient clipping           | 1.0                          |
| Precision                   | Mixed precision (FP16)       |
| Maximum training iterations | 40,000                       |

## Results

Evaluated on a balanced test set of 160,000 tweets:

| Class    | Precision | Recall | F1-score | Support |
| -------- | --------: | -----: | -------: | ------: |
| Negative |     0.878 |  0.898 |    0.888 |  80,000 |
| Positive |     0.896 |  0.876 |    0.886 |  80,000 |

**Accuracy: 88.69%** · **Macro F1: 0.8868** · **Best validation loss: 0.2719**

<!--
![Classification metrics](visualizations/classification_metrics.png) -->

<!-- ![Confusion matrix](visualizations/confusion_matrix.png) -->

### Training Visualizations

![Training and validation loss](visualizations/training_validation_loss.png)

The loss curve shows the training and validation loss throughout approximately 15,000 recorded iterations. Most of the loss reduction occurs during the first 1,000 iterations.

![Learning rate schedule](visualizations/learning_rate_schedule.png)

The learning rate increases linearly during warmup and subsequently follows a cosine decay schedule.

## Project structure

```text
.
├── main.py                 # prepare data, train, evaluate
├── gpt2/
│   ├── config.py           # hyperparameters, flags, paths
│   ├── model/              # attention, layer norm, feed-forward, block, GPT-2
│   ├── data/               # preprocessing, dataset, batch loader
│   ├── training/           # training loop, learning rate schedule
│   ├── evaluation/         # loss estimator, test evaluation
│   ├── visualization/      # plots
│   └── utils/              # checkpoints, DDP setup, GPU memory
├── datasets/               # put sentiment.csv here
├── models/                 # checkpoints
├── visualizations/         # result plots
└── requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/prothom-antor-banik/gpt2-scratch.git
cd gpt2-scratch
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download [Sentiment140 from Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140) and place the original CSV file inside the `datasets/` directory.

Rename the file to:

```text
datasets/sentiment.csv
```

**Important:** Keep a backup of the original CSV. The preprocessing pipeline cleans the original dataset in place when the training, validation, or test split files are missing.

## Usage

```bash
# 2 GPUs
torchrun --standalone --nproc_per_node=2 main.py

# 1 GPU
python main.py
```

The training pipeline automatically:

1. Preprocesses the original dataset if the split files are missing.
2. Creates stratified training, validation, and test splits.
3. Initializes GPT-2 Small with pretrained weights.
4. Fine-tunes the model using PyTorch Distributed Data Parallel when multiple GPUs are available.
5. Evaluates the best checkpoint on the test set.
6. Generates and saves training and evaluation visualizations.

## Checkpoint Resuming

To resume training from existing checkpoints, place the following files inside the `models/` directory:

```text
models/
├── current_model_weights.pth
└── best_model_weights.pth
```

- Keep the original dataset splits unchanged when resuming training to ensure consistency.

- If checkpoints are unavailable, the model starts from pretrained GPT-2 Small weights.

## Set Environment

To store datasets, model checkpoints, and generated visualizations in a custom base directory, set the `GPT2_BASE_DIR` environment variable:

```bash
export GPT2_BASE_DIR=base_directory_name
```

For example, in a Kaggle environment:

```bash
export GPT2_BASE_DIR=/kaggle/working
```

If the variable is not set, the project uses its default base directory.

## Notes

- The project uses pretrained GPT-2 Small weights but implements the Transformer architecture from scratch in PyTorch.
- Distributed training is supported through PyTorch DDP.
- The original Sentiment140 dataset contains no neutral training examples, despite the model having three output logits.
- Dataset files and model checkpoints are not included in the repository.
- Training results may vary depending on hardware, precision, and training configuration.
