from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dagshub
import mlflow
from mlflow import MlflowClient
from mlflow.models import Model
from omegaconf import OmegaConf
import pandas as pd
import pytest

from no_toxic import config
from no_toxic.modeling.moderation_model import ModerationModel

MODEL_NAME = "no-toxic-pre-moderator"
MODEL_ALIAS = "champion"


def _local_artifacts_ready(cfg) -> bool:
   #return (
   #    Path(config.featurizer).exists()
   #    and Path(cfg.paths.model_file).exists()
   #    and Path(cfg.paths.thresholds_file).exists()
   #)
   return False


def _load_local_wrapper(cfg) -> ModerationModel:
    context = SimpleNamespace(
        artifacts={
            "featurizer": str(config.featurizer),
            "model": str(cfg.paths.model_file),
            "thresholds": str(cfg.paths.thresholds_file),
        },
        model_config={
            "labels": list(config.labels),
            "target_recall": cfg.target_recall,
        },
    )
    wrapper = ModerationModel()
    wrapper.load_context(context)
    return wrapper


def _load_mlflow_model(cfg):
    dagshub.init(
        repo_owner=cfg.mlflow.repo_owner,
        repo_name=cfg.mlflow.repo_name,
        mlflow=True,
    )
    client = MlflowClient()

    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model_uri = f"models:/{MODEL_NAME}/{mv.version}"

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

        return mlflow.pyfunc.load_model(str(model_dir))


@pytest.fixture(scope="module")
def predict_fn():
    cfg = OmegaConf.load("params.yaml")

    if _local_artifacts_ready(cfg):
        wrapper = _load_local_wrapper(cfg)
        return lambda text: wrapper.predict([text])[0]

    model = _load_mlflow_model(cfg)
    return lambda text: model.predict(pd.DataFrame({"text": [text]}))[0]