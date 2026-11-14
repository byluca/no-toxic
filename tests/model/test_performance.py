import time

import numpy as np

from no_toxic.featurization import load_interim

LONG_WIKIPEDIA_COMMENT = (
    "I have reviewed the recent edits made to this article and I strongly believe that "
    "several sections lack proper citations from reliable, peer-reviewed academic sources. "
    "Specifically, the historical overview in the third paragraph relies heavily on outdated "
    "blog posts and unverified claims that do not meet Wikipedia neutrality guidelines. "
    "Before we revert any changes or escalate this discussion to the administrative noticeboard, "
    "I suggest we carefully examine the primary references listed on the talk page, verify "
    "each statement against consensus policies, and rewrite the disputed sentences together. "
    "Please refrain from personal attacks and keep the discussion focused strictly on content "
    "quality, verifiable facts, and constructive collaboration among editors so that the page "
    "remains accurate and helpful for every reader."
)

SAMPLE_COMMENTS = [
    "Have a great day!",
    "You are a total idiot and f*ck everything you wrote here!!!",
    "Check https://example.com/article <p>This is unacceptable trash</p> 192.168.1.1",
    "I completely disagree with your point of view, let's discuss it calmly and fairly.",
    LONG_WIKIPEDIA_COMMENT,
] * 4  # 20 realistic comments covering short, noisy, toxic, and long worst-case texts


def test_latency_threshold(predict_fn):
    """Non-functional test verifying P95 inference latency is under 200 ms (Canvas requirement)."""
    try:
        test_df = load_interim("test")
        sample_texts = (
            test_df["comment_text"].head(20).tolist()
            if not test_df.empty
            else SAMPLE_COMMENTS
        )
    except FileNotFoundError:
        sample_texts = SAMPLE_COMMENTS

    # Warm-up phase
    for text in sample_texts[:3]:
        predict_fn(text)

    latencies = []
    for text in sample_texts:
        t0 = time.perf_counter()
        predict_fn(text)
        latencies.append((time.perf_counter() - t0) * 1000)

    p95_latency = float(np.percentile(latencies, 95))
    max_latency_ms = 200.0

    assert p95_latency < max_latency_ms, (
        f"P95 latency is {p95_latency:.2f} ms, exceeding the {max_latency_ms} ms budget."
    )