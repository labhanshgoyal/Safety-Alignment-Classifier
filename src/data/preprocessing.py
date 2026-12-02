from pathlib import Path
import re
from typing import Any, Dict, Tuple
from datasets import Dataset
import pandas as pd


def clean_text(text: str) -> str:
    """Standardizes text by normalizing whitespaces and stripping unprintable characters.

    Args:
        text: Raw input string.

    Returns:
        Cleaned, normalized string.
    """
    if not isinstance(text, str):
        return ""
    # Replace multiple spaces, tabs, and newlines with a single space
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing whitespace
    return text.strip()


def preprocess_toxicity_label(example: Dict[str, Any]) -> Dict[str, Any]:
    """Binarizes the continuous toxicity score into binary 0 (safe) or 1 (toxic).

    Args:
        example: Dataset record dictionary containing 'toxic' score.

    Returns:
        Dictionary with added integer 'label' key.
    """
    example["label"] = 1 if example.get("toxic", 0.0) >= 0.5 else 0
    if "comment_text" in example:
        example["text"] = clean_text(example["comment_text"])
    elif "text" in example:
        example["text"] = clean_text(example["text"])
    return example


def balance_classes(df: pd.DataFrame, target_size: int, random_state: int = 42) -> pd.DataFrame:
    """Balances dataset 50/50 between toxic (1) and non-toxic (0) samples.

    Args:
        df: Pandas DataFrame containing a 'label' column.
        target_size: Total number of samples desired in the balanced output.
        random_state: Seed for reproducible sampling.

    Returns:
        Shuffled DataFrame containing equal number of class 0 and class 1 samples.
    """
    df_label_0 = df[df["label"] == 0]
    df_label_1 = df[df["label"] == 1]

    samples_per_class = target_size // 2
    n_0 = min(len(df_label_0), samples_per_class)
    n_1 = min(len(df_label_1), samples_per_class)

    df_balanced = pd.concat([
        df_label_0.sample(n=n_0, random_state=random_state),
        df_label_1.sample(n=n_1, random_state=random_state),
    ])

    return df_balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def load_toxicity_dataset(directory_path: str) -> Tuple[Any, Any]:
    """Loads and preprocesses train/test splits from local Jigsaw CSV files.

    Args:
        directory_path: Directory path containing train.csv (and test.csv + test_labels.csv).

    Returns:
        Tuple of (train_dataset, test_dataset) mapped with binary labels.
    """
    data_dir = Path(directory_path)
    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"
    test_labels_csv = data_dir / "test_labels.csv"

    if not train_csv.is_file():
        raise FileNotFoundError(
            f"Could not find {train_csv}. Download the Jigsaw CSV files into '{directory_path}' first."
        )

    train_df = pd.read_csv(train_csv)

    if test_csv.is_file() and test_labels_csv.is_file():
        test_df = pd.read_csv(test_csv).merge(pd.read_csv(test_labels_csv), on="id")
        # Kaggle marks unscored test rows with -1; drop them before binarizing labels
        test_df = test_df[test_df["toxic"] != -1].reset_index(drop=True)
    else:
        # Fallback: 80/20 split from train.csv if test_labels.csv is not present
        test_df = train_df.sample(frac=0.2, random_state=42)
        train_df = train_df.drop(test_df.index).reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    train_dataset = Dataset.from_pandas(train_df, preserve_index=False).map(preprocess_toxicity_label)
    test_dataset = Dataset.from_pandas(test_df, preserve_index=False).map(preprocess_toxicity_label)
    return train_dataset, test_dataset