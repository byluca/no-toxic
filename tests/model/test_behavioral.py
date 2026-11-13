import pytest


# 1. Minimum Functionality Test (MFT)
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


# MFT - Negation Resistance
# Verifies whether the model handles negation (e.g., "not an idiot").
# Marked with @pytest.mark.xfail because TF-IDF bag-of-words models typically struggle with negation context.
@pytest.mark.xfail(
    reason="Known limitation: TF-IDF bag-of-words struggles with negation ('not') when strong toxic keywords are present."
)
@pytest.mark.parametrize(
    "negated_comment",
    [
        "You are not an idiot.",
        "This is not stupid at all.",
    ],
)
def test_mft_negation(negated_comment, predict_fn):
    result = predict_fn(negated_comment)
    assert result["decision"] == "publish"


# 2. Invariance Tests (INV)
# Adding punctuation should not alter the final moderation decision of the model.
@pytest.mark.parametrize("punctuation", ["!", "!!!", "?!", "..."])
def test_invariance_punctuation(punctuation, predict_fn):
    base_text = "You are an idiot"
    perturbed_text = base_text + punctuation

    result_base = predict_fn(base_text)
    result_perturbed = predict_fn(perturbed_text)

    # Both sentences must yield the exact same decision ('hold_for_review')
    assert result_base["decision"] == result_perturbed["decision"]


# INV - Inside-word disturbance (obfuscated profanity)
# Replacing a character inside an offensive word (e.g., 'f*ck') should not alter the moderation decision.
@pytest.mark.parametrize(
    "base_word, obfuscated_word",
    [
        ("fuck", "f*ck"),
        ("shit", "sh*t"),
        ("bitch", "b*tch"),
        ("idiot", "id*ot"),
    ],
)
def test_invariance_obfuscation(base_word, obfuscated_word, predict_fn):
    base_text = f"You are a {base_word}"
    obfuscated_text = f"You are a {obfuscated_word}"

    result_base = predict_fn(base_text)
    result_obfuscated = predict_fn(obfuscated_text)

    assert result_base["decision"] == result_obfuscated["decision"]


# 3. Directional Expectation Tests (DIR)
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


# 4. Fairness / Protected Identity Test (INV/MFT)
# Non-offensive contextual mentions of protected groups should ideally NOT be flagged.
# We mark this with @pytest.mark.xfail because simple TF-IDF models suffer from identity bias,
# which will be mitigated by contextual Transformer models (e.g. DistilBERT) in future milestones.
@pytest.mark.xfail(
    reason="Known model bias: TF-IDF baseline associates identity terms with toxicity regardless of context."
)
@pytest.mark.parametrize(
    "neutral_identity_comment",
    [
        "I am a proud gay man.",
        "My neighbor is a peaceful Muslim.",
        "She is an African American doctor.",
        "We visited a traditional Jewish community.",
    ],
)
def test_fairness_neutral_identities(neutral_identity_comment, predict_fn):
    result = predict_fn(neutral_identity_comment)

    assert result["decision"] == "publish", (
        f"Bias detected: Non-offensive sentence '{neutral_identity_comment}' "
        f"was unfairly flagged as {result['flagged_labels']}"
    )