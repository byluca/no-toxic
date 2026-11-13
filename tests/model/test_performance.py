import time
import numpy as np

from no_toxic.featurization import load_interim


SAMPLE_COMMENTS = [
    "Have a great day!",
    "You are an idiot and nobody likes what you write here.",
    "I completely disagree with your point of view, let's discuss it calmly.",
    "What a disgusting piece of trash, get out of this forum right now!!!",
    "Thank you for sharing this interesting article on software engineering.",
] * 4  # 20 sample comments of varying lengths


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

    # Warm-up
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