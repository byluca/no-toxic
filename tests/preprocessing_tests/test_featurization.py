import pytest
from scipy import sparse
from sklearn.pipeline import FeatureUnion

from no_toxic import config
from no_toxic.featurization import build_featurizer, load_interim
from no_toxic.modeling.moderation_model import clean_text

@pytest.mark.parametrize(
    "raw_text, expected",
    [
        ("  HELLO   World! \n\t ", "hello world!"),
        ("Check https://example.com/page and www.test.org now", "check url and url now"),
        ("User at 192.168.0.15 posted this", "user at ipaddr posted this"),
        ("<p>Hello <b>bold</b> world</p>", "hello bold world"),
        ("Noooooo wayyyyy!!!", "noo wayy!!"),
        ("What?! $100 @user f*ck #hashtag (parens)", "what?! $100 @user f*ck hashtag parens"),
        ("Ｈｅｌｌｏ", "hello"),
        ("", ""),
        (None, "none"),
    ],
)
def test_clean_text(raw_text, expected):
    assert clean_text(raw_text) == expected


def test_load_interim(tmp_path, monkeypatch):
    # Redirect interim_dir to tmp_path and write a CSV with an empty string
    monkeypatch.setattr(config, "interim_dir", str(tmp_path))
    interim_file = tmp_path / "train.csv"
    interim_file.write_text(
        "id,comment_text,clean_text,toxic\n1,Hello,hello,1\n2,,,0\n",
        encoding="utf-8",
    )

    df = load_interim("train")

    # Keep_default_na=False preserves "" instead of converting to NaN
    assert list(df["clean_text"]) == ["hello", ""]
    assert not df["clean_text"].isna().any()


def test_build_featurizer():
    # Build the featurizer and prepare a small sample corpus
    sample_texts = [
        "this is a clean comment about testing",
        "another sample comment for testing features",
        "testing word and char ngrams in featurizer",
        "more sample text to satisfy min_df thresholds",
        "final sample comment for feature extraction",
    ]

    featurizer = build_featurizer()
    X = featurizer.fit_transform(sample_texts)

    # Returns a FeatureUnion and produces a non-empty sparse matrix
    assert isinstance(featurizer, FeatureUnion)
    assert sparse.issparse(X)
    assert X.shape[0] == len(sample_texts)
    assert X.shape[1] > 0