# [A8] Comment Toxicity Detection

[![QA for app source code](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/app-QA.yml/badge.svg)](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/app-QA.yml)

[![Tests for the app](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/app-tests.yml/badge.svg)](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/app-tests.yml)

[![QA for the ml code](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/QA.yml/badge.svg)](https://github.com/se4ai2627-uniba/no-toxic/actions/workflows/QA.yml)

M.Sc. Computer Science — Software Engineering for AI-enabled Systems (A.Y. 2026–2027)

Team: No-Toxic

## Abstract

Online communities and discussion forums face overwhelming volumes of user-generated content, making manual moderation slow, costly, and emotionally exhausting. This project implements an automated, production-ready pre-moderation service based on a multi-label text classification system. Incoming comments are scored across six distinct toxicity categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`.

Safe, unflagged comments are published seamlessly, while suspicious comments are routed to a dedicated moderation dashboard for human review.

By adopting a human-in-the-loop architecture, the system aims to support compliance with European regulations, including the EU AI Act and GDPR, ensuring human oversight and preventing decisions from relying exclusively on automated profiling.

## Project milestones and progress

### Milestone 1: Inception and requirements engineering

**Status:** Completed  
**Objective:** Project setup and requirements definition.

**Key deliverables:**

- **Project structure:** Initialized the standardized project structure using Cookiecutter Data Science.
- **Requirements engineering:** Defined system requirements, operational constraints, impact simulation, and ethical safeguards using the Machine Learning Canvas.

**Artifacts and links:**

- Complete Machine Learning Canvas: [ML Canvas](docs/docs/ml_canvas.png).

---

### Milestone 2: Reproducibility, DVC Pipelines & MLflow Tracking

**Status:** Completed  
**Objective:** Implement strict data versioning, fully reproducible data pipelines, and robust experiment tracking.

**Key deliverables:**

- **DVC Initialization & Remote Setup:**
  - Initialized DVC within the project repository (`dvc init`) and installed the S3 plugin (`uv add "dvc[s3]"`) for cloud compatibility.
  - Configured **DagsHub** as the default S3-compatible remote storage (`dvc remote add`), keeping large datasets out of Git while maintaining strict version control pointers (`.dvc`).
- **Reproducible Pipeline (`dvc.yaml`):** Built a structured data pipeline automating the entire workflow fully reproducible using `dvc repro`.
- **Experiment Tracking & Model Registry (MLflow):**
  - **Server & Integration:** Configured MLflow to seamlessly integrate with DagsHub's hosted tracking server (`dagshub.init` and remote tracking URI), enabling centralized logging for the entire team.
  - **Parameter & Metric Logging:** Programmatically tracked hyperparameters and evaluation metrics.

**Artifacts and links:**

- Explore our experiment logs, metrics, and pipeline DAG directly on **[DagsHub (no-toxic)](https://dagshub.com/se4ai2627-uniba/no-toxic)**.

---

### Milestone 3: Code Quality, Automated Testing & ML Validation

**Status:** Completed  
**Objective:** Strengthen code quality and validate the data pipeline, model behavior, inference performance, and dataset quality.

**Key deliverables:**

- **Code Quality (Ruff):** Added Ruff to development dependencies and applied static analysis fixes across the pipeline scripts.
- **Automated Pipeline Testing (Pytest):** Implemented tests for dataset loading, cleaning, training/validation splits, processed data persistence, and TF-IDF feature extraction.
- **Behavioral & Fairness Testing:** Implemented minimum functionality, invariance, and directional expectation tests. Added negation and protected identity cases marked as expected failures (`xfail`).
- **Inference Performance:** Implemented a test checking P95 inference latency against the 200 ms requirement.
- **Test Infrastructure:** Added shared inference fixtures and isolated preprocessing tests using synthetic data and temporary directories.
- **Data Validation (Great Expectations):** Implemented validation for raw, intermediate, and processed data, with six custom NLP expectations and local Data Docs, on the dedicated Great Expectations branch.

**Artifacts and links:**

- Milestone documentation: [Milestone 3](docs/docs/milestone-3.md), including test descriptions, validation coverage, and commands.
- Pytest code: [Preprocessing suite](https://github.com/se4ai2627-uniba/no-toxic/tree/43d5dcdc80e3fda43d417b8ae85f430850179031/tests/preprocessing_tests) and [model suite](https://github.com/se4ai2627-uniba/no-toxic/tree/43d5dcdc80e3fda43d417b8ae85f430850179031/tests/model).
- Great Expectations code: [Validation modules](https://github.com/se4ai2627-uniba/no-toxic/tree/2788b6f35b5051c552584a699e936fa519ff8387/no_toxic/data_validation) and [custom expectations](https://github.com/se4ai2627-uniba/no-toxic/blob/2788b6f35b5051c552584a699e936fa519ff8387/no_toxic/data_validation/custom_expectations.py).
- Execution evidence: [Pytest screenshot](docs/docs/assets/pytest-results.png), [full Pytest output](docs/docs/assets/pytest-results.txt), and [Ruff output](docs/docs/assets/ruff-check.txt).

---

### Milestone 4: Configuration Management, Model Packaging & Serving

**Status:** Completed  
**Objective:** Expose the moderation service via REST API, Gradio UI and Model Context Protocol (MCP); and finally formalize governance through Model and Dataset Cards.

**Key deliverables:**

- **Modular Configuration Management (Hydra):** Replaced hardcoded hyperparameters and environment constants with a modular configuration hierarchy (`conf/config.yaml` and `conf/model/*.yaml` for `logreg`, `calibrated_svc`, and `complement_nb`), decorating `no_toxic/modeling/train.py` with `@hydra.main(...)` to support dynamic parameter injection and CLI overrides while preserving per-label threshold calibration.
- **Model Packaging & Registry Interoperability:** Encapsulated text normalization (`clean_text`), TF-IDF feature extraction (`featurizer.pkl`), multi-label prediction (`model.pkl`), and calibrated triage thresholding (`thresholds.json`) into a custom MLflow `pyfunc` wrapper (`ModerationModel` in `no_toxic/modeling/moderation_model.py`) resolved via the `champion` registry alias in `app/core.py` to prevent train-serving skew.
- **REST API & Human-in-the-Loop Web UI (FastAPI + Gradio):** Implemented a FastAPI service (`app/api.py`) with `lifespan` model management, standardized Pydantic JSON envelopes, health/metadata endpoints (`GET /`, `GET /model-info`), a scoring endpoint (`POST /moderation` returning `publish` vs `hold_for_review`), and a mounted interactive Gradio interface (`GET /gradio`) for human moderators.
- **Agentic Integration via Model Context Protocol (MCP):** Built the `no-toxic-moderation` MCP server (`app/mcp_server.py`) exposing `get_model_info` and `moderate_comment` tools for LLM agents and MCP-compatible clients.
- **Serving & Lifecycle Automated Testing:** Added unit and integration test suites (`app/tests/test_moderation_core.py`, `app/tests/test_api.py`, and `app/tests/test_mcp_server.py`) covering artifact lifecycle management, HTTP `200`/`422`/`503` responses, Gradio input validation, and MCP tool execution.
- **Transparency & Governance Documentation:** Authored standardized Hugging Face Dataset Card and Mitchell et al. Model Card documentation detailing dataset splits, normalization rules, disaggregated metrics, known lexical limitations, and mandatory human-in-the-loop safeguards.

**Artifacts and links:**

- Milestone documentation: [Milestone 4](docs/docs/milestone-4.md), including architecture details, endpoint specifications, test coverage, and run commands.
- Governance cards: [Dataset Card](docs/docs/assets/DATASET_CARD.md) and [Model Card](docs/docs/assets/MODEL_CARD.md).
- Configuration & Packaging code: `conf/`, `no_toxic/modeling/moderation_model.py`, and `app/core.py`.
- Serving & Testing code: `app/api.py`, `app/mcp_server.py`, and `app/tests/`.

---

### Milestone 5: Continuous Integration, Quality Assurance & Containerization

**Status:** Completed  
**Objective:** Automate code quality checks and test execution via GitHub Actions and package the FastAPI moderation service into a lightweight, non-root Docker container.

**Key deliverables:**

- **Continuous Integration & Quality Gates (GitHub Actions):** Configured four automated workflows (`.github/workflows/`) using `uv` caching to enforce Ruff linting and run Pytest suites across both `no_toxic/` and `app/` on pushes and pull requests.
- **Dependency Group Isolation (`pyproject.toml` & `uv.lock`):** Partitioned dependencies into isolated groups (`api`, `mcp`, and `dev`) on Python 3.10 so production containers install only the serving runtime without development or training overhead.
- **Containerization & Non-Root Security (`Dockerfile` & `.dockerignore`):** Built a slim `python:3.10-slim` container using `uv sync --frozen --no-dev --no-install-project --group api`, filtered out training/DVC/MLflow artifacts via `.dockerignore`, and configured an unprivileged `app` user (UID `1000`) serving FastAPI on port `55000`.

**Artifacts and links:**

- Milestone documentation: [Milestone 5](docs/docs/milestone-5.md), including CI workflow matrix, dependency isolation, container architecture, and Docker run commands.
- CI/CD workflows: `.github/workflows/QA.yml`, `.github/workflows/app-QA.yml`, `.github/workflows/tests.yml`, and `.github/workflows/app-tests.yml`.
- Containerization files: `Dockerfile` and `.dockerignore`.

## Project Organization

```text
├── .github
│   └── workflows          <- GitHub Actions CI pipelines (QA.yml, app-QA.yml, tests.yml, app-tests.yml).
│
├── app                    <- Serving interfaces (FastAPI, Gradio UI, MCP server) and serving tests.
│   ├── tests              <- Unit and integration tests for core lifecycle, REST API, and MCP server.
│   ├── api.py             <- FastAPI application and mounted Gradio moderation interface.
│   ├── core.py            <- Centralized MLflow registry loader and inference lifecycle manager.
│   ├── mcp_server.py      <- Model Context Protocol (MCP) server exposing moderation tools.
│   ├── schemas.py         <- Pydantic request/response schemas and validation models.
│   └── settings.py        <- Application and serving environment settings.
│
├── conf                   <- Hydra hierarchical configuration files.
│   ├── model              <- Model-specific hyperparameter configurations (logreg, calibrated_svc, complement_nb).
│   └── config.yaml        <- Global paths, seed, target recall, label names, and tracking settings.
│
├── data
│   ├── external           <- Data from third party sources.
│   ├── interim            <- Intermediate data that has been transformed.
│   ├── processed          <- The final, canonical data sets for modeling.
│   └── raw                <- The original, immutable data dump.
│
├── docs                   <- Documentation configuration and authoring guide.
│   ├── docs               <- MkDocs source pages (milestone-1..5.md), governance cards, and images.
│   ├── README.md          <- Instructions for building and previewing the documentation.
│   └── mkdocs.yml         <- MkDocs configuration and chronological navigation.
│
├── models             <- Shared inference artifacts (ignored by Git).
│
├── notebooks          <- Jupyter notebooks for exploration and prototyping.
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis reports and figures.
│
├── no_toxic           <- Source code for use in this project.
│   ├── data_validation         <- Folder containing the scripts for great expectations
│   ├── modeling
│   │   ├── __init__.py
│   │   ├── evaluate.py         <- Code to evaluate model performance
│   │   ├── moderation_model.py <- Custom MLflow pyfunc wrapper encapsulating preprocessing and inference
│   │   └── train.py            <- Hydra-enabled code to train models and calibrate thresholds
│   ├── __init__.py             <- Makes no_toxic a Python module
│   ├── config.py               <- Store useful variables and configuration
│   ├── dataset_cleaning.py     <- Scripts to clean and split the dataset
│   └── featurization.py        <- Code to create features (TF-IDF) for modeling
│
├── tests
│   ├── model                   <- Behavioutal ml model tests
│   └── preprocessing_tests     <- Tests on the preprocessing functions
│
├── .dockerignore      <- Exclusions for minimal Docker build context.
├── Dockerfile         <- Non-root production container definition for FastAPI serving.
├── LICENSE            <- Open-source license if one is chosen
├── README.md          <- The top-level README for developers using this project.
├── dvc.yaml           <- Reproducible data and modeling pipeline.
├── dvc.lock           <- Locked DVC pipeline dependencies and outputs.
├── pyproject.toml     <- Project configuration file with package metadata, dependency groups, and Ruff rules.
└── uv.lock            <- Locked Python dependency versions.