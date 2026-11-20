import pandas as pd
import pytest

from no_toxic import config
from no_toxic.dataset_cleaning import (
    find_data_file,
    load_raw_data,
    save_processed,
    split_train_val,
)


def test_split_train_val():
    # Synthetic dataset with frequent (>=5) and rare (<5, >=2 for stratify) combinations
    n_rows = 40
    rows = []
    for i in range(n_rows):
        row = {label: 0 for label in config.labels}
        row["id"] = f"id_{i}"
        row["comment_text"] = f"Sample comment {i}"
        if i < 20:
            row["toxic"] = 1
        elif i >= 38:
            # Rare combination (occurs 2 times < 5 -> triggers fallback stratification)
            row["toxic"] = 1
            row["threat"] = 1
        rows.append(row)
    df = pd.DataFrame(rows)

    tr, va = split_train_val(df, val_size=0.2)

    assert isinstance(tr, pd.DataFrame)
    assert isinstance(va, pd.DataFrame)
    assert len(tr) + len(va) == n_rows
    assert len(va) == 8
    assert list(tr.index) == list(range(len(tr)))
    assert list(va.index) == list(range(len(va)))
    assert set(tr["id"]).isdisjoint(set(va["id"]))


def test_save_processed(tmp_path, monkeypatch):
    # Redirect interim_dir to an isolated temporary directory
    monkeypatch.setattr(config, "interim_dir", str(tmp_path))
    df = pd.DataFrame(
        {
            "id": ["1", "2"],
            "comment_text": ["Visit http://site.com now!", "<b>Clean</b> text"],
            "toxic": [1, 0],
        }
    )

    save_processed(df, "sample")

    out_file = tmp_path / "sample.csv"
    assert out_file.exists()
    saved = pd.read_csv(out_file)
    assert "clean_text" in saved.columns
    assert list(saved["clean_text"]) == ["visit url now!", "clean text"]


def test_find_data_file_missing_exits(tmp_path, monkeypatch):
    # Empty raw_dir directory
    monkeypatch.setattr(config, "raw_dir", str(tmp_path))

    # Verify that SystemExit(1) is raised
    with pytest.raises(SystemExit) as exc_info:
        find_data_file("non_existent")
    assert exc_info.value.code == 1


@pytest.mark.parametrize("filename", ["train.csv", "train.csv.zip"])
def test_find_data_file_found(tmp_path, monkeypatch, filename):
    # Create a dummy .csv or .csv.zip file inside a subdirectory of raw_dir
    monkeypatch.setattr(config, "raw_dir", str(tmp_path))
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    expected_file = nested_dir / filename
    expected_file.write_text("id,comment_text\n1,hello\n", encoding="utf-8")

    found_path = find_data_file("train")

    assert found_path == str(expected_file)


def test_load_raw_data(tmp_path, monkeypatch):
    # Redirect raw_dir to tmp_path and create tiny mock CSVs
    monkeypatch.setattr(config, "raw_dir", str(tmp_path))

    train_data = pd.DataFrame(
        {
            "id": ["tr_1", "tr_2"],
            "comment_text": ["Valid train comment", None],
            **{label: [1, 0] for label in config.labels},
        }
    )
    train_data.to_csv(tmp_path / "train.csv", index=False)

    test_data = pd.DataFrame(
        {
            "id": ["te_1", "te_2", "te_3"],
            "comment_text": ["Valid test comment", None, "Unlabeled comment"],
        }
    )
    test_data.to_csv(tmp_path / "test.csv", index=False)

    test_labels_data = pd.DataFrame(
        {
            "id": ["te_1", "te_2", "te_3"],
            **{label: [1, 0, -1] for label in config.labels},
        }
    )
    test_labels_data.to_csv(tmp_path / "test_labels.csv", index=False)

    train_df, test_df = load_raw_data()

    # NaN comments replaced with "", test merged with labels, and -1 rows dropped
    assert list(train_df["comment_text"]) == ["Valid train comment", ""]
    assert list(test_df["id"]) == ["te_1", "te_2"]
    assert list(test_df["comment_text"]) == ["Valid test comment", ""]
    assert list(test_df.index) == [0, 1]
    for label in config.labels:
        assert label in test_df.columns
        assert (test_df[label] != -1).all()