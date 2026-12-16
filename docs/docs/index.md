# :material-shield-check: Welcome to [A8] Comment Toxicity Detection

!!! quote "Automated pre-moderation service for online communities."
    Developed for the *Software Engineering for AI-enabled Systems* course (M.Sc. Computer Science, University of Bari Aldo Moro).

---

## :material-radar: Project Overview

Online communities and discussion forums face overwhelming volumes of user-generated content, making manual moderation slow, costly, and emotionally exhausting. This project implements a production-ready pre-moderation service based on a **multi-label text classification system** across six distinct toxicity categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`.

!!! tip "How it works (Human-in-the-loop)"
    ```text
              [Incoming Comment]
                      │
                      ▼
             { Toxicity Detector }
             ├── Safe? ──► Publish Immediately
             └── Toxic? ─► Route to Human Moderator Dashboard
    ```

---

## :material-map-legend: Explore the Project Lifecycle

Use the navigation menu to explore our engineering progress:

- **:material-flag-triangle: [Milestone 1](milestone-1.md)** — Requirements engineering, business objectives, and ethical safeguards (ML Canvas).
- **:material-source-branch: [Milestone 2](milestone-2.md)** — Data versioning, reproducible pipelines (DVC), and experiment tracking (MLflow).
- **:material-test-tube: [Milestone 3](milestone-3.md)** — Code quality, automated tests, inference checks, and data validation with Great Expectations.
- **:material-api: [Milestone 4](milestone-4.md)** — MLflow `pyfunc` packaging, FastAPI/Gradio/MCP serving, Hydra configuration, and Model/Dataset Cards.
- **:material-docker: [Milestone 5](milestone-5.md)** — Continuous integration (GitHub Actions), automated Ruff/Pytest checks, and non-root Docker containerization.
- **:material-rocket-launch: [Getting Started](getting-started.md)** — Step-by-step guide to set up the environment and reproduce the code[cite: 35].