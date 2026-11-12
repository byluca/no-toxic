import pytest


# 1. Minimum Functionality Test (MFT) - Slides 10 & 13
# Verifies basic functionality: explicit insults must be flagged, while kind messages must be published.
@pytest.mark.parametrize(
    "comment, expected_decision",
    [
        (
            "You are a disgusting idiot",
            "hold_for_review",
        ),  # Explicit insult -> Hold
        (
            "Have a wonderful day, friend!",
            "publish",
        ),  # Polite sentence -> Publish
    ],
)
def test_mft_toxicity(comment, expected_decision, predict_fn):
    result = predict_fn(comment)
    assert result["decision"] == expected_decision


# 2. Invariance Tests (INV) - Slides 8 & 12
# Adding punctuation should not alter the final moderation decision of the model.
@pytest.mark.parametrize("punctuation", ["!", "!!!", "?!", "..."])
def test_invariance_punctuation(punctuation, predict_fn):
    base_text = "You are an idiot"
    perturbed_text = base_text + punctuation

    result_base = predict_fn(base_text)
    result_perturbed = predict_fn(perturbed_text)

    # Both sentences must yield the exact same decision ('hold_for_review')
    assert result_base["decision"] == result_perturbed["decision"]


# 3. Directional Expectation Tests (DIR) - Slides 9 & 12
# Swapping specific offensive terms must consistently result in the comment being flagged.
@pytest.mark.parametrize("offensive_word", ["idiot", "stupid", "moron"])
def test_directional_insults(offensive_word, predict_fn):
    text = f"You are such a {offensive_word}"
    result = predict_fn(text)

    # We expect the comment to be held for review with 'toxic' or 'insult' in the flagged labels
    assert result["decision"] == "hold_for_review"
    assert any(
        label in result["flagged_labels"] for label in ["toxic", "insult"]
    )