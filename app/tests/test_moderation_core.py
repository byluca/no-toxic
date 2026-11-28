"""Unit tests for `no_toxic.modeling.moderation_model` (`clean_text` and `ModerationModel`)."""

import json
import pickle
from types import SimpleNamespace

import numpy as np

from no_toxic.modeling.moderation_model import ModerationModel, clean_text


class _DummyFeaturizer:
    """Minimal featurizer stub returning a zero matrix of matching batch size."""

    def transform(self, texts):
        return np.zeros((len(texts), 2))


class _DummyClassifier:
    """Minimal multi-label classifier stub returning fixed probabilities."""

    def predict_proba(self, X):
        # Simulate 6 category probabilities per sample: high for 'toxic' (0.90), low for the rest (0.05)
        return np.tile([0.90, 0.05, 0.05, 0.05, 0.05, 0.05], (X.shape[0], 1))


def test_clean_text_normalizes_urls_ips_html_and_repeats():
    raw = "Check http://example.com from 192.168.1.1 <b>NOOOOOO</b>!!!"
    cleaned = clean_text(raw)
    assert cleaned == "check url from ipaddr noo !!"


def test_moderation_model_predict_and_describe(tmp_path):
    labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    thresholds = {label: 0.50 for label in labels}

    feat_path = tmp_path / "featurizer.pkl"
    model_path = tmp_path / "model.pkl"
    thr_path = tmp_path / "thresholds.json"

    with open(feat_path, "wb") as fd:
        pickle.dump(_DummyFeaturizer(), fd)
    with open(model_path, "wb") as fd:
        pickle.dump(_DummyClassifier(), fd)
    with open(thr_path, "w", encoding="utf-8") as fd:
        json.dump(thresholds, fd)

    context = SimpleNamespace(
        artifacts={
            "featurizer": str(feat_path),
            "model": str(model_path),
            "thresholds": str(thr_path),
        },
        model_config={"labels": labels, "target_recall": 0.90},
    )

    wrapper = ModerationModel()
    wrapper.load_context(context)

    desc = wrapper.describe()
    assert desc["labels"] == labels
    assert desc["target_recall"] == 0.90

    results = wrapper.predict(["You are sooooo toxic http://spam.test"])
    assert len(results) == 1
    assert results[0]["cleaned_text"] == "you are soo toxic url"
    assert results[0]["decision"] == "hold_for_review"
    assert results[0]["flagged_labels"] == ["toxic"]
    assert results[0]["probabilities"]["toxic"] == 0.9