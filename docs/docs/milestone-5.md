# :material-docker: Milestone 5: Continuous Integration, Quality Assurance & Containerization

!!! abstract "Milestone Objective"
    **Objective:** Automate static code analysis and test execution across both the ML pipeline and serving interfaces using GitHub Actions, enforce dependency group isolation with `uv`, and package the FastAPI moderation service into a lightweight, non-root Docker container for reproducible deployment.

---

## :material-github: 1. Automated CI/CD & Quality Gates (GitHub Actions)

Building on the test suites established in Milestones 3 and 4, we configured four automated **GitHub Actions** workflows under `.github/workflows/` running on `ubuntu-24.04` with `astral-sh/setup-uv` and dependency caching enabled.

**CI Workflows (`.github/workflows/`):**

| Workflow File | Trigger Events | Target Scope | Execution Command |
| --- | --- | --- | --- |
| **`QA.yml`** | `push`, `pull_request` | ML pipeline source code (`no_toxic/`) | `uv run ruff check no_toxic/` |
| **`app-QA.yml`** | `push`, `pull_request` | Core loader, REST API, Gradio & MCP server (`app/`) | `uv run ruff check app/` |
| **`tests.yml`** | `pull_request` (targeting `main`) | Preprocessing, behavioral, fairness & latency suites (`tests/`) | `uv run pytest tests/ -v` |
| **`app-tests.yml`** | `pull_request` | Serving lifecycle, API endpoints & MCP tools (`app/tests/`) | `uv run pytest app/tests/ -v` |

---

## :material-package-variant: 2. Dependency Group Isolation (`pyproject.toml` & `uv.lock`)

To prevent unnecessary bloat in production deployments while keeping local development reproducible, project dependencies are locked in `uv.lock` (`requires-python = ">=3.10,<3.11"`) and partitioned into dedicated dependency groups:

- **Core (`project.dependencies`):** Minimal runtime packages required for MLflow `pyfunc` loading and inference (`scikit-learn`, `mlflow`, `dagshub`, `pandas`, `numpy`, `python-dotenv`).
- **`api` Group:** Web serving and interactive moderator dashboard dependencies (`fastapi[standard]`, `gradio`).
- **`mcp` Group:** Agentic integration dependencies (`mcp[cli]`).
- **`dev` Group:** Pipeline orchestration, data validation, testing, linting, and documentation tools (`dvc[s3]`, `great-expectations`, `hydra-core`, `pytest`, `ruff`, `mkdocs`, `mkdocs-material`).

---

## :material-docker: 3. Containerization & Security Hardening (`Dockerfile` & `.dockerignore`)

To ensure consistent execution across environments without shipping training data or development tools, we containerized the FastAPI moderation service using a slim image and strict build context exclusions defined in the `.dockerignore`.

**Container Architecture (`Dockerfile`):**

- **Base Image & Package Manager:** Starts from `python:3.10-slim` and copies the official `uv` binary from `ghcr.io/astral-sh/uv:latest`.
- **Reproducible Runtime Install:** Executes `uv sync --frozen --no-dev --no-install-project --group api` and clears the `uv` cache (`uv cache clean`) to minimize image footprint.
- **Non-Root Execution:** Provisions a dedicated unprivileged user and group (`app`, UID/GID `1000`), transfers ownership of `/app`, and switches to `USER app` before starting the process.
- **Runtime Entrypoint:** Exposes port `55000` and launches the production FastAPI server via `uv run --no-sync fastapi run app/api.py --host 0.0.0.0 --port 55000`.

---

## :material-rocket-launch-outline: 4. Running the Containerized Service & CI Checks

!!! tip "Reproduce Milestone 5 Workflows"
    Ensure your local `.env` file contains valid DagsHub/MLflow credentials before launching the container so `app/core.py` can pull the `champion` model artifact at startup:

    ```bash
    # Build the production Docker image
    docker build -t no-toxic-api .

    # Run the container exposing FastAPI (/docs) and Gradio (/gradio) on port 55000
    docker run -d -p 55000:55000 --env-file .env --name no-toxic-service no-toxic-api
    ```