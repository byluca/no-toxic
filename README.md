# [A8] Comment Toxicity Detection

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

## Project Organization

```text
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- Documentation configuration and authoring guide.
│   ├── docs           <- MkDocs source pages and images.
│   ├── README.md      <- Instructions for building and previewing the documentation.
│   └── mkdocs.yml     <- MkDocs configuration and chronological navigation.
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
│   ├── data_validation     <- Folder containing the scripts for great expectations
│   ├── modeling
│   │   ├── __init__.py
│   │   ├── evaluate.py     <- Code to evaluate model performance
│   │   └── train.py        <- Code to train models
│   ├── __init__.py         <- Makes no_toxic a Python module
│   ├── config.py           <- Store useful variables and configuration
│   ├── dataset_cleaning.py <- Scripts to clean and split the dataset
│   └── featurization.py    <- Code to create features (TF-IDF) for modeling
│
├── tests
│   ├── model                 <- Behavioutal ml model tests
│   └── preprocessing_tests   <- Tests on the preprocessing functions
│
├── LICENSE            <- Open-source license if one is chosen
├── README.md          <- The top-level README for developers using this project.
├── dvc.yaml           <- Reproducible data and modeling pipeline.
├── dvc.lock           <- Locked DVC pipeline dependencies and outputs.
├── pyproject.toml     <- Project configuration file with package metadata and tools.
└── uv.lock            <- Locked Python dependency versions.

```
