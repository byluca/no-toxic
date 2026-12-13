"""FastAPI service exposing the moderation core + Gradio UI."""

from contextlib import asynccontextmanager
from datetime import datetime
from functools import wraps
from http import HTTPStatus

from fastapi import FastAPI, Request
import gradio as gr

from app import core
from app.schemas import ModeratePayload


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the champion from the Registry once at startup; discard at shutdown."""

    core.load_model()

    yield

    core.unload_model()


app = FastAPI(
    title="Moderation API (Registry-backed)",
    description="Comment moderation service loading the champion model from the MLflow Registry.",
    version="0.1",
    lifespan=lifespan,
)


def construct_response(f):
    """Construct a uniform JSON response for an endpoint's results."""

    @wraps(f)
    def wrap(request: Request, *args, **kwargs):
        results = f(request, *args, **kwargs)

        response = {
            "message": results["message"],
            "method": request.method,
            "status-code": results["status-code"],
            "timestamp": datetime.now().isoformat(),
            "url": str(request.url),
        }

        if "data" in results:
            response["data"] = results["data"]

        return response

    return wrap


@app.get("/", tags=["General"])
@construct_response
def _index(request: Request):
    """Root endpoint."""
    return {
        "message": HTTPStatus.OK.phrase,
        "status-code": HTTPStatus.OK,
        "data": {"message": "Moderation service is up. Visit `/docs` or `/gradio`."},
    }


@app.get("/model-info", tags=["Prediction"])
@construct_response
def _get_model_info(request: Request):
    """Return registry metadata, labels, thresholds and test metrics of the champion."""
    return {
        "message": HTTPStatus.OK.phrase,
        "status-code": HTTPStatus.OK,
        "data": core.get_model_info(),
    }


@app.post("/moderation", tags=["Prediction"])
@construct_response
def _moderate(request: Request, payload: ModeratePayload):
    """Moderate a single comment using the champion model."""
    try:
        result = core.moderate(payload.text)
    except core.ArtifactsNotLoadedError as error:
        return {
            "message": str(error),
            "status-code": HTTPStatus.SERVICE_UNAVAILABLE,
        }

    return {
        "message": HTTPStatus.OK.phrase,
        "status-code": HTTPStatus.OK,
        "data": {
            "model_name": core.get_model_info()["name"],
            "original_text": payload.text,
            **result,
        },
    }


def _gradio_predict(text: str) -> tuple[str, str, dict[str, float]]:
    """Run moderation for the Gradio UI and return decision, labels, and scores."""
    if not text or not text.strip():
        return "invalid_input", "Please enter a non-empty comment", {}

    result = core.moderate(text)
    decision = (
        " HOLD FOR REVIEW (Human Moderator Required)"
        if result["decision"] == "hold_for_review"
        else " PUBLISH (Safe Comment)"
    )
    flagged = ", ".join(result.get("flagged_labels", [])) or "none"
    probs = result.get("probabilities", {})
    return decision, flagged, probs


gradio_interface = gr.Interface(
    fn=_gradio_predict,
    inputs=gr.Textbox(
        label="Comment Text",
        lines=3,
        placeholder="Enter a user comment to evaluate for pre-moderation...",
    ),
    outputs=[
        gr.Textbox(label="Moderation Decision"),
        gr.Textbox(label="Flagged Categories"),
        gr.Label(label="Toxicity Probabilities (6 Labels)", show_heading=False),
    ],
    title="No-Toxic: Automated Pre-Moderation Dashboard",
    description=(
        "Human-in-the-Loop pre-moderation prototype. "
        "Comments exceeding category thresholds are held for human review."
    ),
    article="Software Engineering for AI-enabled Systems — Università degli Studi di Bari Aldo Moro.",
    examples=[
        ["Thank you for sharing this clear and helpful explanation!"],
        ["You are completely stupid and nobody wants you here."],
    ],
)

app = gr.mount_gradio_app(app, gradio_interface, path="/gradio")
