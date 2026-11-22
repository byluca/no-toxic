# :material-source-branch: Milestone 2: Reproducibility, DVC Pipelines & MLflow Tracking

!!! success "Milestone Status: Completed"
    **Objective:** Implement strict data versioning, build fully reproducible execution pipelines, and establish a robust experiment tracking infrastructure.

---

## :material-cloud-sync: 1. Data Versioning & DagsHub Integration (DVC)

To overcome the "reproducibility crisis" in machine learning, we successfully decoupled heavy data management from our Git repository.

**DVC Initialization:**

- We initialized DVC (`dvc init`) inside the project root.
- We installed the S3 protocol plugin (`uv add "dvc[s3]"`) to enable seamless communication with cloud object storage.

**Remote Storage Setup:**

- We configured **DagsHub** as our primary S3-compatible remote storage (`dvc remote add`).
- Datasets (e.g., `train.csv`) are safely stored in the cloud. Git only tracks the lightweight metadata pointer files (`.dvc`), keeping the repository clean. Any team member can retrieve the exact dataset version tied to a specific Git commit simply by executing `dvc pull` right after cloning the repository.

---

## :material-sitemap: 2. Reproducible Data Pipeline (`dvc.yaml`)

We implemented a declarative data pipeline, for tracking and reproducing our machine learning workflow in a correct and shared way. This ensures that every step is executed in the correct order and tracked properly.

**Pipeline Stages:**

- **preprocess (`uv run no_toxic/dataset_cleaning.py`):** handles raw text normalization, missing values, wrong test labels, and train/val splits. It takes the dataset files from `data/raw` folder as input and outputs the cleaned version inside `data/interim`;
- **featurize (`uv run no_toxic/featurization.py`):** applies TF-IDF vectorization to transform the raw text into dense numerical feature matrices. Takes as input the csv files from `data/interim` abd outputs the featurizer in `models` and the numeric features in `data/processed`;
- **train (`uv run no_toxic/modeling/train.py`):** runs the training and produces the classification model. It takes as inputs the features from `data/processed` and outputs the model and the `thresholds.json` in `models`;
- **test (`uv run no_toxic/modeling/evaluate.py`):** runs the evaluation of the model to calculate the metrics. It takes the features of the test set from `data/processed`, model and thresholds from `models` and produces csv outputs that are saved in `reports`.

**Execution & Verification:**

- The entire pipeline can be seamlessly reproduced locally and remotely using:

    ```bash
    dvc repro
    ```

- Upon execution, DVC builds a Directed Acyclic Graph (DAG) and generates a `dvc.lock` file to lock all dependencies, parameters, and MD5 hashes.

---

## :material-chart-bell-curve-cumulative: 3. Experiment Tracking (MLflow)

To scientifically monitor, compare, and select our model iterations, we integrated MLflow tracking with DagsHub's remote server.

!!! info "Centralized MLflow Tracking"
    We configured MLflow to connect to DagsHub’s hosted tracking server via `dagshub.init`, allowing the entire team to log and visualize experiments in a shared, centralized workspace.

**Parameter & Metric Logging:**

- We programmatically tracked critical hyperparameters (e.g., regularization strength `C`, class weights).
- We logged the most important evaluation metrics like **Macro Recall**, per label **F2**, and **latency**.

**Code Lineage & Artifacts:**

- Every training run is automatically linked to its exact Git commit hash, guaranteeing code lineage.
- Model artifacts (the trained estimators) and evaluation outputs are securely serialized and pushed to the remote artifact store.
