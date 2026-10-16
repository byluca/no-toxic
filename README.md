# [A8] Comment Toxicity Detection

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

**M.Sc. Computer Science — Software Engineering for AI-enabled Systems (A.Y. 2026–2027)**

**Team:** No-Toxic

## Abstract

Online communities and discussion forums face overwhelming volumes of user-generated content, making manual moderation slow, costly, and emotionally exhausting. This project implements an automated, production-ready pre-moderation service based on a multi-label text classification system. Incoming comments are scored across six distinct toxicity categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`.

Safe, unflagged comments are published seamlessly, while suspicious comments are routed to a dedicated moderation dashboard for human review.

By adopting a **human-in-the-loop architecture**, the system aims to support compliance with European regulations, including the EU AI Act and GDPR, ensuring human oversight and preventing decisions from relying exclusively on automated profiling.

## Project milestones and progress

### Milestone 1: Inception and requirements engineering

**Status:** Completed

**Objective:** Project setup and requirements definition.

#### Key deliverables

- **Project structure:** Initialized the standardized project structure using Cookiecutter Data Science.
- **Requirements engineering:** Defined system requirements, operational constraints, impact simulation, and ethical safeguards using the Machine Learning Canvas.

#### Artifacts and links

- **Complete Machine Learning Canvas:** [`docs/docs/ml_canvas.png`](docs/docs/ml_canvas.png)

## Project Organization

```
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
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         no_toxic and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── no_toxic   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes no_toxic a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------
