import logging
from typing import Any

import dagshub
import mlflow
import pandas as pd
from mlflow import MlflowClient
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from mlflow.models import Model

from app import settings

logger = logging.getLogger(__name__)
artifacts: dict[str, Any] = {}


class ArtifactsNotLoadedError(RuntimeError):
    """Raised when moderation is requested before the artifacts are loaded."""


class LabelNotFoundError(LookupError):
    """Raised when a threshold is requested for a label the model does not predict."""

def load_model() -> None:
    """Initialize DagsHub MLflow and load the champion model version."""
    dagshub.init(repo_owner="se4ai2627-uniba", repo_name="no-toxic", mlflow=True)
    mlflow.set_tracking_uri(settings.tracking_uri)
    client = MlflowClient()

    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    model_uri = f"models:/{settings.model_name}/{mv.version}"

    with TemporaryDirectory() as temp_dir:
         model_dir = Path(
             mlflow.artifacts.download_artifacts(
                 artifact_uri=model_uri,
                 dst_path=temp_dir,
             )
         )

         metadata_path = model_dir / "MLmodel"
         metadata = Model.load(metadata_path)
         pyfunc_config = metadata.flavors["python_function"]
         code_path = pyfunc_config.get("model_code_path", "")

         if "\\" in code_path:
             pyfunc_config["model_code_path"] = PureWindowsPath(code_path).name
             metadata.save(metadata_path)

         model = mlflow.pyfunc.load_model(str(model_dir))

    artifacts.clear()
    artifacts.update(
        model=model,
        impl=model.unwrap_python_model(),
        version=mv.version,
        run_id=mv.run_id,
        metrics=client.get_run(mv.run_id).data.metrics if mv.run_id else {},
    )


def unload_model() -> None:
    artifacts.clear()


def _require_loaded() -> None:
    if "model" not in artifacts:
        raise ArtifactsNotLoadedError(
            "Moderation model is not loaded. Call `core.load_models()` first.")


def get_model_info() -> dict:
    _require_loaded()
    info = artifacts["impl"].describe()
    return {
        "name": settings.model_name,
        "source": "mlflow-registry",
        "alias": settings.model_alias,
        "version": artifacts["version"],
        "run_id": artifacts["run_id"],
        "labels": info["labels"],
        "thresholds": info["thresholds"],
        "target_recall": info["target_recall"],
        "metrics": artifacts["metrics"],
    }


def moderate(text: str) -> dict[str, Any]:
    _require_loaded()
    return artifacts["model"].predict(pd.DataFrame({"text": [text]}))[0]
