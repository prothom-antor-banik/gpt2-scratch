import pandas as pd
from sklearn.model_selection import train_test_split


def clean_raw_dataset(file_name: str):
  df = pd.read_csv(file_name, header=None, encoding="ISO-8859-1")

  df = df.iloc[:, [-1, 0]]
  df.columns = ["text", "label"]

  df["label"] = df["label"].map({0: 0, 2: 1, 4: 2})
  df = df.dropna(subset=["label"])
  df["label"] = df["label"].astype(int)

  df = df.sample(frac=1, random_state=42).reset_index(drop=True)
  df.to_csv(file_name, index=False, encoding="utf-8")

  print(df.head())
  print(df["label"].value_counts())


def split_dataset(
    input_file:str,
    train_file:str="train.csv",
    validation_file:str="validation.csv",
    test_file:str="test.csv",
):
    random_state=42
    df = pd.read_csv(input_file, encoding="utf-8")

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=random_state, shuffle=True, stratify=df["label"])
    validation_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_state, shuffle=True, stratify=temp_df["label"])

    train_df.to_csv(train_file, index=False, encoding="utf-8")
    validation_df.to_csv(validation_file, index=False, encoding="utf-8")
    test_df.to_csv(test_file, index=False, encoding="utf-8")

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"Testing samples: {len(test_df)}")

    return None