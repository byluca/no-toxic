"""Unit tests for `app.core`."""

from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import pytest

from app import core
from app.core import (
    ArtifactsNotLoadedError,
    get_model_info,
    load_model,
    moderate,
    unload_model,
)


class _DummyImpl:
    """Stand-in per `unwrap_python_model()` (espone `describe()`)."""

    labels: ClassVar[list[str]] = [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]
    thresholds: ClassVar[dict[str, float]] = {label: 0.5 for label in labels}
    target_recall = 0.90

    def describe(self):
        return {
            "labels": list(self.labels),
            "thresholds": dict(self.thresholds),
            "target_recall": self.target_recall,
        }


@pytest.fixture(autouse=True)
def _reset_artifacts():
    """Ogni test parte e finisce con il registro `artifacts` vuoto."""
    unload_model()
    yield
    unload_model()


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """Sostituisce DagsHub, MLflow, MlflowClient e settings con dei fake."""
    impl = _DummyImpl()
    fake_model = MagicMock()
    fake_model.unwrap_python_model.return_value = impl
    fake_model.predict.side_effect = (
        lambda df: [{"text": t, "decision": "allow"} for t in df["text"]]
    )

    model_dir = tmp_path / "downloaded_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n",
        encoding="utf-8",
    )

    fake_mv = SimpleNamespace(version="7", run_id="run-abc")
    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.return_value = fake_mv
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"f1": 0.9})
    )

    fake_mlflow = MagicMock()
    fake_mlflow.artifacts.download_artifacts.return_value = str(model_dir)
    fake_mlflow.pyfunc.load_model.return_value = fake_model
    fake_dagshub = MagicMock()

    fake_settings = SimpleNamespace(
        model_name="toxicity",
        model_alias="champion",
        tracking_uri="file:///tmp/mlruns",
    )

    monkeypatch.setattr(core, "MlflowClient", lambda: fake_client)
    monkeypatch.setattr(core, "mlflow", fake_mlflow)
    monkeypatch.setattr(core, "dagshub", fake_dagshub)
    monkeypatch.setattr(core, "settings", fake_settings)

    return SimpleNamespace(
        impl=impl,
        model=fake_model,
        model_dir=model_dir,
        client=fake_client,
        mlflow=fake_mlflow,
        dagshub=fake_dagshub,
        settings=fake_settings,
        mv=fake_mv,
    )


def test_require_loaded_raises_when_not_loaded():
    with pytest.raises(ArtifactsNotLoadedError):
        get_model_info()
    with pytest.raises(ArtifactsNotLoadedError):
        moderate("hello")


def test_load_model_populates_artifacts(fake_env):
    load_model()

    expected_uri = f"models:/{fake_env.settings.model_name}/{fake_env.mv.version}"

    assert core.artifacts["model"] is fake_env.model
    assert core.artifacts["impl"] is fake_env.impl
    assert core.artifacts["version"] == "7"
    assert core.artifacts["run_id"] == "run-abc"
    assert core.artifacts["metrics"] == {"f1": 0.9}

    fake_env.dagshub.init.assert_called_once()
    fake_env.client.get_model_version_by_alias.assert_called_once_with(
        fake_env.settings.model_name, fake_env.settings.model_alias
    )
    fake_env.mlflow.set_tracking_uri.assert_called_once_with(
        fake_env.settings.tracking_uri
    )
    fake_env.mlflow.artifacts.download_artifacts.assert_called_once()
    assert (
        fake_env.mlflow.artifacts.download_artifacts.call_args.kwargs["artifact_uri"]
        == expected_uri
    )
    fake_env.mlflow.pyfunc.load_model.assert_called_once_with(str(fake_env.model_dir))


def test_get_model_info_after_load(fake_env):
    load_model()
    info = get_model_info()

    assert info["name"] == fake_env.settings.model_name
    assert info["source"] == "mlflow-registry"
    assert info["alias"] == fake_env.settings.model_alias
    assert info["version"] == "7"
    assert info["run_id"] == "run-abc"
    assert info["labels"] == _DummyImpl.labels
    assert info["thresholds"] == _DummyImpl.thresholds
    assert info["target_recall"] == 0.90
    assert info["metrics"] == {"f1": 0.9}


def test_moderate_after_load(fake_env):
    load_model()
    result = moderate("You are sooooo toxic")
    assert result == {"text": "You are sooooo toxic", "decision": "allow"}


def test_unload_clears_artifacts(fake_env):
    load_model()
    assert core.artifacts
    unload_model()
    assert core.artifacts == {}
