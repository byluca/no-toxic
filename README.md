# [A8] Comment Toxicity Detection

M.Sc. Computer Science — Software Engineering for AI-enabled Systems (A.Y. 2026–2027)

Team: No-Toxic

## Abstract

Online communities and discussion forums face overwhelming volumes of user-generated content, making manual moderation slow, costly, and emotionally exhausting. This project implements an automated, production-ready pre-moderation service based on a multi-label text classification system. Incoming comments are scored across six distinct toxicity categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`.

Safe, unflagged comments are published seamlessly, while suspicious comments are routed to a dedicated moderation dashboard for human review.

By adopting a human-in-the-loop architecture, the system aims to support compliance with European regulations, including the EU AI Act and GDPR, ensuring human oversight and preventing decisions from relying exclusively on automated profiling.

---

## Project milestones and progress

### Milestone 1: Inception and requirements engineering

**Status:** Completed  
**Objective:** Project setup and requirements definition.

**Key deliverables:**

- **Project structure:** Initialized the standardized project structure using Cookiecutter Data Science.
- **Requirements engineering:** Defined system requirements, operational constraints, impact simulation, and ethical safeguards using the Machine Learning Canvas.

**Artifacts and links:**

- Complete Machine Learning Canvas: `docs/docs/img/ml_canvas.png`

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


## Project Organization
```text
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks for exploration and prototyping (e.g., BERT & TF-IDF).
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         no_toxic and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment
│
├── setup.cfg          <- Configuration file for flake8
│
└── no_toxic           <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes no_toxic a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset_cleaning.py     <- Scripts to clean and split the dataset
    │
    ├── featurization.py        <- Code to create features (TF-IDF) for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── evaluate.py         <- Code to evaluate model performance          
    │   └── train.py            <- Code to train models
    │
    └── tests                   <- Unit and system tests 

```
