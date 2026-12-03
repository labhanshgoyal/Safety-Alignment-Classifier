import pandas as pd
import pytest

from data.preprocessing import (
    balance_classes,
    clean_text,
    load_toxicity_dataset,
    preprocess_toxicity_label,
)


def test_clean_text_normalizes_whitespace_and_non_strings():
    assert clean_text("  Hello   world \n\t test!  ") == "Hello world test!"
    assert clean_text(None) == ""
    assert clean_text(12345) == ""


@pytest.mark.parametrize(
    "score, expected_label",
    [(0.0, 0), (0.49, 0), (0.5, 1), (0.95, 1)],
)
def test_preprocess_toxicity_label_threshold(score, expected_label):
    example = {"comment_text": "  Sample\ncomment  ", "toxic": score}
    processed = preprocess_toxicity_label(example)

    assert processed["label"] == expected_label
    assert processed["text"] == "Sample comment"


def test_balance_classes_returns_equal_counts():
    df = pd.DataFrame({
        "text": [f"msg_{i}" for i in range(30)],
        "label": [0] * 20 + [1] * 10,
    })

    balanced = balance_classes(df, target_size=12, random_state=42)

    assert len(balanced) == 12
    assert (balanced["label"] == 0).sum() == 6
    assert (balanced["label"] == 1).sum() == 6


def test_load_toxicity_dataset_filters_unscored_test_rows(tmp_path):
    pd.DataFrame({
        "id": ["1", "2"],
        "comment_text": ["nice day", "bad word"],
        "toxic": [0.0, 1.0],
    }).to_csv(tmp_path / "train.csv", index=False)

    pd.DataFrame({
        "id": ["a", "b", "c"],
        "comment_text": ["good", "toxic", "unscored"],
    }).to_csv(tmp_path / "test.csv", index=False)

    pd.DataFrame({
        "id": ["a", "b", "c"],
        "toxic": [0, 1, -1],
    }).to_csv(tmp_path / "test_labels.csv", index=False)

    train_ds, test_ds = load_toxicity_dataset(str(tmp_path))

    assert len(train_ds) == 2
    # Row 'c' had toxic == -1 and must be filtered out
    assert len(test_ds) == 2
    assert list(test_ds["label"]) == [0, 1]


def test_load_toxicity_dataset_raises_on_missing_train(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_toxicity_dataset(str(tmp_path))