# :material-api: Milestone 4: Configuration Management, Model Packaging & Serving

!!! abstract "Milestone Objective"
    **Objective:** Standardize experiment configuration with Hydra and package the end-to-end inference pipeline into an interoperable MLflow pyfunc model. Expose the moderation service via REST API, Gradio UI and Model Context Protocol (MCP); and finally formalize governance through Model and Dataset Cards.

---

## :material-tune-variant: 1. Modular Configuration Management (Hydra)

Building on the training workflow established in Milestone 2, we replaced hardcoded hyperparameters and environment constants with a modular **Hydra** configuration hierarchy under `conf/`.

**Configuration Hierarchy (`conf/`):**

- **`conf/config.yaml`:** Centralizes global settings, including processed dataset paths (`data/processed`), deterministic random seed (`seed: 42`), per-label calibration target (`target_recall: 0.90`), target label names, and MLflow/DagsHub tracking coordinates.
- **`conf/model/logreg.yaml`:** Defines hyperparameters for the class-balanced `OneVsRestClassifier(LogisticRegression)` baseline.
- **`conf/model/calibrated_svc.yaml`:** Defines hyperparameters for `CalibratedClassifierCV` wrapping `LinearSVC`.
- **`conf/model/complement_nb.yaml`:** Defines hyperparameters for `ComplementNB`.

**Unified Training Entrypoint (`no_toxic/modeling/train.py`):**

We decorated `train.py` with `@hydra.main(...)` so that model selection, hyperparameters, and tracking targets are injected dynamically via `DictConfig`, while preserving post-hoc per-label threshold calibration (`select_thresholds` $\rightarrow$ `models/thresholds.json`) and enabling seamless command-line overrides (e.g., `model=complement_nb`).

---

## :material-package-variant-closed: 2. Model Packaging, Registry Interoperability & Core Lifecycle

To eliminate **train-serving skew** and decouple serving interfaces from internal preprocessing details, we refactored model serialization into an MLflow `pyfunc` wrapper (`ModerationModel`) and centralized registry loading inside `app/core.py`.

**`ModerationModel` Wrapper & Core Loader (`app/core.py`):**

- **`load_context` / `predict`:** Encapsulates text normalization (`clean_text`), TF-IDF feature extraction (`featurizer.pkl`), multi-label probability prediction (`model.pkl`), and calibrated triage thresholding (`thresholds.json`) into a single registry artifact (`champion` alias).
- **`load_model` / `unload_model`:** Initializes DagsHub, resolves the `champion` alias via `MlflowClient`, downloads the MLflow `pyfunc` artifacts into memory, and exposes model metadata through `unwrap_python_model().describe()`.

**Core Lifecycle Tests (`app/tests/test_moderation_core.py`):**

**`test_require_loaded_raises_when_not_loaded`** checks that calling `get_model_info()` or `moderate()` before loading artifacts raises `ArtifactsNotLoadedError`.

**`test_load_model_populates_artifacts`** checks that `load_model()` initializes DagsHub, resolves the `champion` model version, downloads the MLflow artifacts, and populates the in-memory `artifacts` registry.

**`test_get_model_info_after_load`** checks that `get_model_info()` returns the expected model name, registry source, alias, version, run ID, labels, thresholds, `target_recall`, and evaluation metrics.

**`test_moderate_after_load`** checks that `moderate()` forwards raw text to the loaded `pyfunc` model and returns the predicted moderation decision.

**`test_unload_clears_artifacts`** checks that `unload_model()` clears all loaded entries from the in-memory `artifacts` dictionary.

---

## :material-web: 3. REST API & Human-in-the-Loop Web UI (`app/api.py`)

We initialized the `app/` serving package and added the required web serving dependencies (`fastapi`, `gradio`, `mcp`, `httpx`) to `pyproject.toml` and `uv.lock`.

**FastAPI Service & Gradio Mount (`app/api.py`):**

- **Lifecycle & Envelopes:** Uses FastAPI's `lifespan` context manager to call `core.load_model()` at startup and `core.unload_model()` on shutdown, returning standardized JSON envelopes (`message`, `method`, `status-code`, `timestamp`, `url`, and `data`) validated with **Pydantic**.
- **Exposed Endpoints:**

| Method & Route | Description |
| --- | --- |
| `GET /` | Root health endpoint returning service status inside the standard JSON envelope |
| `GET /model-info` | Returns active model name, registry alias (`champion`), version, labels, calibrated thresholds, and metrics |
| `POST /moderation` | Scores an input `{"text": ...}` payload and returns `cleaned_text`, per-label probabilities, `flagged_labels`, and triage `decision` (`publish` vs `hold_for_review`), or HTTP `503` if artifacts are not loaded |
| `GET /gradio` | Mounted **Gradio** web interface (`_gradio_predict`) allowing human moderators to test comments interactively |

**API & Gradio Tests (`app/tests/test_api.py`):**

**`test_index`** checks that `GET /` returns HTTP `200 OK` with the expected response envelope and welcome message.

**`test_gradio_mounted`** checks that the Gradio interface is mounted and reachable at `GET /gradio`.

**`test_model_info`** checks that `GET /model-info` returns the active model metadata, registry alias, version, labels, thresholds, `target_recall`, and evaluation metrics.

**`test_moderation_publish`** checks that `POST /moderation` routes benign comments to `publish` with an empty `flagged_labels` list and per-label probabilities.

**`test_moderation_hold_for_review`** checks that `POST /moderation` routes toxic comments to `hold_for_review` with the expected `flagged_labels`.

**`test_moderation_artifacts_not_loaded`** checks that `POST /moderation` returns HTTP `503 Service Unavailable` when `ArtifactsNotLoadedError` is raised.

**`test_moderation_invalid_payload`** checks that missing, empty, whitespace-only, or non-string JSON payloads are rejected with HTTP `422 Unprocessable Entity`.

**`test_gradio_predict_helpers`** checks that `_gradio_predict` rejects empty or whitespace-only inputs with an `invalid_input` status tuple.

---

## :material-robot-outline: 4. Agentic Integration via Model Context Protocol (`app/mcp_server.py`)

To make the moderation service directly invocable by LLM agents and MCP-compatible clients (such as LM Studio and MCP Inspector), we implemented the **`no-toxic-moderation`** MCP server using **`FastMCP`** over `STDIO` transport, sharing the same `app.core` lifecycle manager.

**Exposed MCP Tools:**

- **`get_model_info`:** Returns metadata, supported toxicity labels, calibrated thresholds, and metrics for the active registry model.
- **`moderate_comment`:** Evaluates a single raw comment string (`text`) and returns its structured moderation decision, cleaned text, flagged labels, and probabilities.

**MCP Server Tests (`app/tests/test_mcp_server.py`):**

**`test_mcp_server_metadata_and_registered_tools`** checks the server name (`no-toxic-moderation`), instructions, and registration of the `get_model_info` and `moderate_comment` tools.

**`test_lifespan_loads_and_unloads_models`** checks that entering and exiting the async MCP `lifespan` context manager calls `core.load_model()` on startup and `core.unload_model()` on shutdown.

**`test_get_model_info_returns_model_info`** checks that the `get_model_info` tool exposes the loaded model metadata dictionary.

**`test_moderate_comment_publish`** checks that `moderate_comment` returns `publish` with no flagged labels for benign comments.

**`test_moderate_comment_hold_for_review`** checks that `moderate_comment` flags toxic text and returns `hold_for_review`.

**`test_moderate_comment_raises_tool_error_when_not_loaded`** checks that `moderate_comment` translates `ArtifactsNotLoadedError` into an MCP `ToolError`.

**`test_mcp_tool_validation_rejects_empty_inputs`** checks that Pydantic and MCP input validation reject empty or whitespace-only `text` arguments.

---

## :material-file-certificate-outline: 5. Transparency & Governance Documentation

To document system capabilities, dataset provenance, and operational boundaries, we authored standardized governance documentation under `docs/docs/`:

- **`docs/docs/DATASET_CARD.md`:** Documents the Jigsaw Toxic Comment dataset splits, `clean_text` normalization rules, class prevalence skew, and historical identity-term correlations following the Hugging Face Dataset Card specification.
- **`docs/docs/MODEL_CARD.md`:** Documents the `tfidf-logreg-wrapper` architecture, threshold calibration methodology, disaggregated evaluation results, known lexical limitations (such as syntactic negation and benign identity mentions), environmental footprint, and mandatory human-in-the-loop operational recommendations following Mitchell et al.'s Model Card framework.

---

## :material-rocket-launch-outline: 6. Running the Services & Serving Tests

!!! tip "Reproduce Milestone 4 Workflows"
    Ensure your environment is synced (`uv sync`) and DagsHub credentials are configured before running training overrides, serving interfaces, or serving tests:

    ```bash
    # Inspect or override Hydra configuration during training
    uv run python no_toxic/modeling/train.py model=complement_nb --cfg job

    # Launch FastAPI (/docs) and Gradio UI (/gradio)
    uv run fastapi dev app/api.py

    # Launch MCP Inspector against the FastMCP server
    npx @modelcontextprotocol/inspector uv run python app/mcp_server.py

    # Run core, REST API, and MCP server tests
    uv run pytest app/tests/ -v
    ```