import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy import sparse

from no_toxic import config
from no_toxic.featurization import build_featurizer, load_features, load_interim
from no_toxic.modeling.moderation_model import ModerationModel
from no_toxic.modeling.train import build_model, select_thresholds


def _artifacts_ready() -> bool:
    return (
        Path(config.featurizer).exists()
        and Path(config.model).exists()
        and Path(config.thresholds).exists()
    )


def _processed_ready() -> bool:
    return all(
        Path(config.processed_dir, f"X_{name}.npz").exists()
        and Path(config.processed_dir, f"y_{name}.npy").exists()
        for name in ("train", "val", "test")
    )


def _interim_ready() -> bool:
    return all(
        Path(config.interim_dir, f"{name}.csv").exists()
        for name in ("train", "val", "test")
    )


def _ensure_interim() -> None:
    if _interim_ready():
        return
    from no_toxic.dataset_cleaning import (
        load_raw_data,
        save_processed,
        split_train_val,
    )

    Path(config.interim_dir).mkdir(parents=True, exist_ok=True)
    train_raw, test_raw = load_raw_data()
    train_df, val_df = split_train_val(train_raw)
    save_processed(train_df, "train")
    save_processed(val_df, "val")
    save_processed(test_raw, "test")


def _ensure_processed() -> None:
    if _processed_ready() and Path(config.featurizer).exists():
        return

    Path(config.processed_dir).mkdir(parents=True, exist_ok=True)
    Path(config.models_dir).mkdir(parents=True, exist_ok=True)

    train, val, test = (load_interim(n) for n in ("train", "val", "test"))
    featurizer = build_featurizer()
    X_train = featurizer.fit_transform(train["clean_text"])
    X_val = featurizer.transform(val["clean_text"])
    X_test = featurizer.transform(test["clean_text"])

    for name, X, df in (
        ("train", X_train, train),
        ("val", X_val, val),
        ("test", X_test, test),
    ):
        sparse.save_npz(
            str(Path(config.processed_dir, f"X_{name}.npz")), X
        )
        np.save(
            str(Path(config.processed_dir, f"y_{name}.npy")),
            df[config.labels].values.astype(int),
        )

    with open(config.featurizer, "wb") as fd:
        pickle.dump(featurizer, fd, pickle.HIGHEST_PROTOCOL)


def _train_artifacts(cfg) -> None:
    labels = list(config.labels)
    Path(cfg.paths.models_dir).mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_features("train")
    X_val, y_val = load_features("val")

    model = build_model(cfg)
    model.fit(X_train, y_train)

    with open(cfg.paths.model_file, "wb") as fd:
        pickle.dump(model, fd, pickle.HIGHEST_PROTOCOL)

    p_val = model.predict_proba(X_val)
    thresholds = select_thresholds(
        y_val, p_val, labels=labels, target_recall=cfg.target_recall
    )
    with open(cfg.paths.thresholds_file, "w", encoding="utf-8") as fd:
        json.dump(thresholds, fd, indent=2)


@pytest.fixture(scope="module")
def predict_fn():
    cfg = OmegaConf.load("params.yaml")

    if not _artifacts_ready():
        _ensure_interim()
        _ensure_processed()
        _train_artifacts(cfg)

    context = SimpleNamespace(
        artifacts={
            "featurizer": str(config.featurizer),
            "model": str(config.model),
            "thresholds": str(config.thresholds),
        },
        model_config={
            "labels": list(config.labels),
            "target_recall": cfg.target_recall,
        },
    )

    wrapper = ModerationModel()
    wrapper.load_context(context)

    return lambda text: wrapper.predict([text])[0]