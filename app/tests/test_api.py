from http import HTTPStatus
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest


@pytest.fixture
def client(monkeypatch):
    """Create a TestClient with mocked `app.core` so tests don't hit DagsHub/MLflow."""
    import app.api as api_module

    fake_model_info = {
        "name": "toxic-comment-classifier",
        "source": "mlflow-registry",
        "alias": "champion",
        "version": "3",
        "run_id": "run-123456",
        "labels": ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
        "thresholds": {
            "toxic": 0.45,
            "severe_toxic": 0.50,
            "obscene": 0.50,
            "threat": 0.50,
            "insult": 0.50,
            "identity_hate": 0.50,
        },
        "target_recall": 0.85,
        "metrics": {"test_f2_macro": 0.81},
    }

    def fake_moderate(text: str) -> dict:
        if "bad" in text.lower():
            return {
                "cleaned_text": text.strip().lower(),
                "decision": "hold_for_review",
                "flagged_labels": ["toxic"],
                "probabilities": {
                    "toxic": 0.92,
                    "severe_toxic": 0.02,
                    "obscene": 0.04,
                    "threat": 0.01,
                    "insult": 0.03,
                    "identity_hate": 0.01,
                },
            }
        return {
            "cleaned_text": text.strip().lower(),
            "decision": "publish",
            "flagged_labels": [],
            "probabilities": {
                label: 0.05 for label in fake_model_info["labels"]
            },
        }

    load_mock = MagicMock(name="load_model")
    unload_mock = MagicMock(name="unload_model")

    monkeypatch.setattr(api_module.core, "load_model", load_mock)
    monkeypatch.setattr(api_module.core, "unload_model", unload_mock)
    monkeypatch.setattr(api_module.core, "get_model_info", lambda: fake_model_info)
    monkeypatch.setattr(api_module.core, "moderate", fake_moderate)

    with TestClient(api_module.app) as test_client:
        yield test_client

    load_mock.assert_called_once()
    unload_mock.assert_called_once()


def _assert_envelope(body: dict, method: str, expected_status: int, expected_message: str):
    assert body["message"] == expected_message
    assert body["method"] == method
    assert body["status-code"] == expected_status
    assert "timestamp" in body
    assert "url" in body


def test_index(client: TestClient):
    response = client.get("/")
    assert response.status_code == HTTPStatus.OK

    body = response.json()
    _assert_envelope(body, "GET", HTTPStatus.OK, HTTPStatus.OK.phrase)
    assert "data" in body
    assert "message" in body["data"]


def test_gradio_mounted(client: TestClient):
    response = client.get("/gradio")
    assert response.status_code == HTTPStatus.OK


def test_model_info(client: TestClient):
    response = client.get("/model-info")
    assert response.status_code == HTTPStatus.OK

    body = response.json()
    _assert_envelope(body, "GET", HTTPStatus.OK, HTTPStatus.OK.phrase)

    data = body["data"]
    assert data["name"] == "toxic-comment-classifier"
    assert data["source"] == "mlflow-registry"
    assert data["alias"] == "champion"
    assert data["version"] == "3"
    assert data["run_id"] == "run-123456"
    assert data["target_recall"] == pytest.approx(0.85)
    assert "toxic" in data["labels"]
    assert set(data["thresholds"].keys()) == set(data["labels"])
    assert data["metrics"]["test_f2_macro"] == pytest.approx(0.81)


def test_moderation_publish(client: TestClient):
    raw_text = "Great post!"
    response = client.post("/moderation", json={"text": raw_text})
    assert response.status_code == HTTPStatus.OK

    body = response.json()
    _assert_envelope(body, "POST", HTTPStatus.OK, HTTPStatus.OK.phrase)

    data = body["data"]
    assert data["model_name"] == "toxic-comment-classifier"
    assert data["original_text"] == raw_text
    assert data["cleaned_text"] == "great post!"
    assert data["decision"] == "publish"
    assert data["flagged_labels"] == []
    assert "toxic" in data["probabilities"]


def test_moderation_hold_for_review(client: TestClient):
    response = client.post("/moderation", json={"text": "This is bad content"})
    assert response.status_code == HTTPStatus.OK

    data = response.json()["data"]
    assert data["decision"] == "hold_for_review"
    assert "toxic" in data["flagged_labels"]


def test_moderation_artifacts_not_loaded(client: TestClient, monkeypatch):
    import app.api as api_module

    error_msg = "Moderation model is not loaded. Call `core.load_models()` first."

    def raise_not_loaded(_text: str):
        raise api_module.core.ArtifactsNotLoadedError(error_msg)

    monkeypatch.setattr(api_module.core, "moderate", raise_not_loaded)

    response = client.post("/moderation", json={"text": "Some comment"})
    body = response.json()
    _assert_envelope(body, "POST", HTTPStatus.SERVICE_UNAVAILABLE, error_msg)
    assert "data" not in body


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "  "}, {"text": 123}])
def test_moderation_invalid_payload(client: TestClient, payload):
    response = client.post("/moderation", json=payload)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_gradio_predict_helpers():
    import app.api as api_module

    assert api_module._gradio_predict("") == (
        "invalid_input",
        "Please enter a non-empty comment",
        {},
    )
    assert api_module._gradio_predict("   ") == (
        "invalid_input",
        "Please enter a non-empty comment",
        {},
    )