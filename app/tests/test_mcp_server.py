import asyncio
from unittest.mock import MagicMock

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError
import pytest

from app import mcp_server


@pytest.fixture
def mock_core(monkeypatch):
    """Mock `app.core` functions called by `mcp_server` without hitting DagsHub/MLflow."""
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
                "probabilities": {"toxic": 0.92},
            }
        return {
            "cleaned_text": text.strip().lower(),
            "decision": "publish",
            "flagged_labels": [],
            "probabilities": {"toxic": 0.04},
        }
    

    load_mock = MagicMock(name="load_model")
    unload_mock = MagicMock(name="unload_model")

    monkeypatch.setattr(mcp_server.core, "load_model", load_mock)
    monkeypatch.setattr(mcp_server.core, "unload_model", unload_mock)
    monkeypatch.setattr(mcp_server.core, "get_model_info", lambda: fake_model_info)
    monkeypatch.setattr(mcp_server.core, "moderate", fake_moderate)


    return {
        "load_mock": load_mock,
        "unload_mock": unload_mock,
        "model_info": fake_model_info,
    }


def test_mcp_server_metadata_and_registered_tools():
    assert mcp_server.mcp.name == "no-toxic-moderation"
    assert mcp_server.mcp.instructions is not None

    tools = asyncio.run(mcp_server.mcp.list_tools())
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"get_model_info", "moderate_comment"}


def test_lifespan_loads_and_unloads_models(mock_core):
    async def _run_lifespan():
        async with mcp_server.lifespan(mcp_server.mcp):
            mock_core["load_mock"].assert_called_once()
            mock_core["unload_mock"].assert_not_called()
        mock_core["unload_mock"].assert_called_once()

    asyncio.run(_run_lifespan())


def test_get_model_info_returns_model_info(mock_core):
    result = mcp_server.get_model_info()
    assert result == mock_core["model_info"]


def test_moderate_comment_publish(mock_core):
    result = mcp_server.moderate_comment("Thank you for sharing this!")
    assert result["decision"] == "publish"
    assert result["flagged_labels"] == []


def test_moderate_comment_hold_for_review(mock_core):
    result = mcp_server.moderate_comment("You are bad and toxic")
    assert result["decision"] == "hold_for_review"
    assert "toxic" in result["flagged_labels"]


def test_moderate_comment_raises_tool_error_when_not_loaded(monkeypatch):
    error_msg = "Moderation model is not loaded. Call `core.load_models()` first."

    def raise_not_loaded(_text: str):
        raise mcp_server.core.ArtifactsNotLoadedError(error_msg)

    monkeypatch.setattr(mcp_server.core, "moderate", raise_not_loaded)

    with pytest.raises(ToolError, match="Moderation model is not loaded"):
        mcp_server.moderate_comment("Some comment")


@pytest.mark.parametrize(
    "tool_name,arguments",
    [
        ("moderate_comment", {"text": ""}),
        ("moderate_comment", {"text": " "}),
    ],
)
def test_mcp_tool_validation_rejects_empty_inputs(mock_core, tool_name, arguments):
    with pytest.raises((ValidationError, ToolError)):
        asyncio.run(mcp_server.mcp.call_tool(tool_name, arguments))
