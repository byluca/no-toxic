from pathlib import Path

import pytest

from no_toxic import config
from no_toxic.modeling.evaluate import load_inference_artifacts, moderate_comment


@pytest.fixture(scope="module")
def predict_fn():
    """Load the saved inference artifacts (featurizer, model, thresholds)

    and expose the original moderate_comment function for testing.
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

    featurizer, model, thresholds = load_inference_artifacts()

    return lambda text: moderate_comment(text, featurizer, model, thresholds)