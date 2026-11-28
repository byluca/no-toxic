from pathlib import Path
from types import SimpleNamespace

import pytest

from no_toxic import config
from no_toxic.modeling.moderation_model import ModerationModel


@pytest.fixture(scope="module")
def predict_fn():
    """Load the saved inference artifacts into ModerationModel
    and expose a single-comment prediction callable for behavioral & performance tests.
    """
    model_path = Path(config.model)
    featurizer_path = Path(config.featurizer)
    thresholds_path = Path(config.thresholds)

    # Safely skip tests if any required artifact is missing on the local machine
    if not (
        model_path.exists()
        and featurizer_path.exists()
        and thresholds_path.exists()
    ):
        pytest.skip(
            "Inference artifacts not found. Please run DVC pipeline or train.py first."
        )

    context = SimpleNamespace(
        artifacts={
            "featurizer": str(featurizer_path),
            "model": str(model_path),
            "thresholds": str(thresholds_path),
        },
        model_config={
            "labels": list(config.labels),
            "target_recall": config.target_recall,
        },
    )

    wrapper = ModerationModel()
    wrapper.load_context(context)

    return lambda text: wrapper.predict([text])[0]