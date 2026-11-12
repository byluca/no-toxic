import json
import pickle
from pathlib import Path
import numpy as np
import pytest
from no_toxic import config
from no_toxic.featurization import clean_text


def _moderate(text, featurizer, model, thresholds):
    """Local inference helper that replicates the logic of evaluate.py

    without triggering DagsHub authorization during testing.
    """
    x = featurizer.transform([clean_text(text)])
    probs = model.predict_proba(x)[0]
    flagged = [l for l, p in zip(config.labels, probs) if p >= thresholds[l]]
    return {
        "decision": "hold_for_review" if flagged else "publish",
        "flagged_labels": flagged,
        "probabilities": {
            l: round(float(p), 4) for l, p in zip(config.labels, probs)
        },
    }


@pytest.fixture(scope="module")
def predict_fn():
    """Load the saved inference artifacts (featurizer, model, thresholds)

    and expose a helper function to moderate incoming test comments.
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

    with open(featurizer_path, "rb") as fd:
        featurizer = pickle.load(fd)
    with open(model_path, "rb") as fd:
        model = pickle.load(fd)
    with open(thresholds_path) as fd:
        thresholds = json.load(fd)

    return lambda text: _moderate(text, featurizer, model, thresholds)