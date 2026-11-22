# :material-test-tube: Milestone 3: Code Quality, Automated Testing & ML Validation

!!! abstract "Milestone Objective"
    **Objective:** Strengthen code quality, implement automated tests for the data pipeline and model, and introduce data validation with Great Expectations.

---

## :material-code-braces: 1. Code Quality & Static Analysis (Ruff)

Building on the reproducible pipeline implemented in Milestone 2, we added **Ruff** to the development dependencies and applied static analysis fixes to the preprocessing, featurization, training, and evaluation scripts.

The changes improved string formatting, imports, and the handling of unused variables. The latest `uv run ruff check` completed successfully.

---

## :material-flask-outline: 2. Automated Pipeline Testing (Pytest)

We added **Pytest** to the development dependencies and implemented isolated tests using synthetic datasets, temporary directories, and configuration overrides.

**Dataset Cleaning (`tests/preprocessing_tests/test_dataset_cleaning.py`):**

**`test_split_train_val`** checks split sizes, reset indexes, and non-overlapping training and validation IDs, including a rare label combination.

**`test_save_processed`** checks that saving a dataset creates the CSV file and its expected cleaned-text column.

**`test_find_data_file_missing_exits`** checks that a missing input file terminates the lookup with exit code 1.

**`test_find_data_file_found`** checks that CSV and zipped CSV files are discovered inside nested raw-data directories.

**`test_load_raw_data`** checks missing-comment handling, test-label merging, removal of rows with invalid labels, and index resetting.

**Feature Extraction (`tests/preprocessing_tests/test_featurization.py`):**

**`test_clean_text`** checks text normalization for whitespace, URLs, IP addresses, HTML, repeated characters, Unicode, and empty inputs.

**`test_load_interim`** checks that loading an intermediate CSV preserves empty cleaned comments instead of converting them to missing values.

**`test_build_featurizer`** checks that the TF-IDF feature union produces a non-empty sparse matrix with one row per input comment.

---

## :material-brain: 3. Behavioral Testing & Fairness

We implemented **Minimum Functionality Tests (MFT)**, **Invariance Tests (INV)**, and **Directional Expectation Tests (DIR)** to test these properties of the model, around the existing moderation function.

**Model Behavior (`tests/model/test_behavioral.py`):**

**`test_mft_toxicity`** checks that an explicit insult is held for review and a friendly comment is published.

**`test_mft_negation`** checks that negated insults are published and records the baseline's expected negation failures through `xfail`.

**`test_invariance_punctuation`** checks that changing punctuation preserves the moderation decision.

**`test_invariance_obfuscation`** checks that replacing a character inside an offensive word preserves the moderation decision.

**`test_directional_insults`** checks that selected insults trigger review and flag at least one of the `toxic` or `insult` labels.

**`test_fairness_neutral_identities`** checks that neutral identity statements are published, with `xfail` marking expected baseline limitations.

!!! warning "Expected Failures & Unexpected Passes"
    Negation and protected-identity cases are marked with `pytest.mark.xfail`. An `XFAIL` records an expected failure; an `XPASS` records a case that passed despite that marker. Both outcomes remain visible in the execution evidence.

---

## :material-timer-outline: 4. Inference Performance & Test Fixtures

**`test_latency_threshold`** checks that P95 inference latency remains below **200 milliseconds** after warm-up, using intermediate test comments or a predefined set of 20 fallback comments.

**`predict_fn`** loads the saved featurizer, classifier, and thresholds once per test module and exposes the existing moderation function to the tests.

We moved DagsHub initialization into the execution block of `evaluate.py`, preventing initialization during test imports.

---

## :material-database-check: 5. Data Validation (Great Expectations)

We implemented **Great Expectations** validation for raw CSV files, intermediate cleaned datasets, and processed TF-IDF feature matrices.

**Raw Data (`raw_data_validation.py` and `expectation_builders.py`):**

**`raw_train_expectations`** checks required columns, unique 16-character hexadecimal IDs, non-null text, text types and lengths, binary labels, and per-label prevalence bounds.

**`raw_test_expectations`** checks the raw test schema, IDs, text constraints, and the absence of shared IDs between training and test data.

**`raw_test_labels_expectations`** checks label-file structure, allowed label values, matching test IDs and row counts, and consistent use of the `-1` sentinel across labels.

**Intermediate Data (`interim_data_validation.py`):**

**`dataset_expectations`** checks cleaned-text types, allowed characters, whitespace normalization, text lengths, and binary labels on the training, validation, and test splits.

**Processed Features (`processed_data_validation.py`):**

**`collect_metrics`** reads each saved TF-IDF matrix and records its dimensionality, shape, sparse format, numeric type, and negative-value count.

**`dataset_expectations`** requires a non-empty two-dimensional CSR matrix with `float64` values and no negative entries.

**Custom NLP Expectations (`custom_expectations.py`):**

The six custom expectations are inspired by their counterparts in the [Deepchecks NLP data integrity checks](https://docs.deepchecks.com/stable/nlp/auto_checks/data_integrity/index.html).

**`ExpectConflictingLabelRatioToBeBelow`** limits the proportion of rows whose identical text has conflicting label combinations to at most 1%.

**`ExpectTextDuplicatesToBeBelow`** limits the proportion of rows participating in repeated text values to at most 2%.

**`ExpectFrequentSubstringsToBeBelow`** requires the most frequent sequence of four to six words to appear in fewer than 5% of sampled comments.

**`ExpectSpecialCharactersRatioToBeBelow`** allows at most 1% of comments to exceed a 10% share of characters outside letters, digits, whitespace, and standard punctuation.

**`ExpectTextPropertyOutliersToBeBelow`** limits the highest reported outlier ratio across six text properties to 10%, using bounds of Q1 minus twice the IQR and Q3 plus twice the IQR. The six properties are character count, word count, average word length, vocabulary richness, digit ratio, and alphabetic-character ratio.

**`ExpectPropertyLabelCorrelationToBeBelow`** checks text-property predictiveness using five-fold decision-tree validation, requiring transformed balanced-accuracy scores of at most 0.3 and no skipped property-label relationships.

**Dataset Coverage:**

| Input dataset | Validation checks applied |
| --- | --- |
| Raw training comments | Built-in schema/value/prevalence checks + all six custom NLP expectations |
| Raw test comments | Built-in schema/value checks, train/test ID disjointness, and text-only NLP expectations (duplicates, frequent substrings, special characters, text-property outliers) |
| Raw test labels | Built-in schema/value checks + custom alignment/sentinel expectations (`ExpectTestLabelIdsToMatch`, `ExpectTestLabelRowCountToMatch`, `ExpectLabelSentinelConsistency`) |
| Intermediate training, validation, and test comments | Built-in `clean_text`/label checks + text-only NLP expectations on `clean_text` (duplicates, frequent substrings, special characters, text-property outliers) |
| Processed training, validation, and test features | Built-in `ExpectColumnValuesToBeInSet` checks on `collect_metrics` (2D non-empty CSR matrix, `float64`, zero negative values) |

**Validation Runner (`gx_runner.py`):**

**`StageRunner.run`** creates the suite and checkpoint, validates a DataFrame, logs blocking failures (`FAIL`) separately from non-blocking statistical warnings (`WARN`), and prints failed checks without exposing source comment values.

**`StageRunner.finish`** builds local HTML Data Docs under `reports/gx_docs/<stage>`, writes a stage summary report to `reports/gx_<stage>.json`, and returns success when all three dataset validations in the stage pass blocking checks.

!!! tip "Run Data Validation"
    Data validation is integrated into the DVC pipeline via the `validate_raw`, `validate_interim`, and `validate_processed` stages in `dvc.yaml`, running automatically before `preprocess`, `featurize`, and `train` when you execute:

    ```bash
    uv run dvc repro
    ```

    Each stage writes a summary report in `reports/gx_<stage>.json` and builds local HTML Data Docs in `reports/gx_docs/<stage>`, which are kept locally as DVC outputs (ignored by Git). Blocking structural failures stop the pipeline, while statistical warnings on text properties and label predictability are logged without blocking execution.

---

## :material-file-document-outline: Artifacts & Links

**Pytest Sources:** [Preprocessing tests](https://github.com/se4ai2627-uniba/no-toxic/tree/2e83712d0a9b4ecb7e2ff9a9bb7ab1bc44d4e205/tests/preprocessing_tests) and [model tests](https://github.com/se4ai2627-uniba/no-toxic/tree/2e83712d0a9b4ecb7e2ff9a9bb7ab1bc44d4e205/tests/model) on `milestone-3`.

**Great Expectations Sources:** [Custom expectations](https://github.com/se4ai2627-uniba/no-toxic/blob/2788b6f35b5051c552584a699e936fa519ff8387/no_toxic/data_validation/custom_expectations.py), [raw-suite builders](https://github.com/se4ai2627-uniba/no-toxic/blob/2788b6f35b5051c552584a699e936fa519ff8387/no_toxic/data_validation/expectation_builders.py), and [stage runners](https://github.com/se4ai2627-uniba/no-toxic/tree/2788b6f35b5051c552584a699e936fa519ff8387/no_toxic/data_validation), documented at commit `2788b6f`.

!!! tip "Reproduce the Development Checks"
    For the full Pytest suite, have the inference outputs under `models/`. Run the development checks from the project root.

    ```bash
    uv run ruff check
    uv run pytest -v
    ```

**Execution Evidence:** [Ruff output](assets/ruff-check.txt), [full Pytest output](assets/pytest-results.txt), and [Pytest screenshot](assets/pytest-results.png).

Ruff passed. Pytest collected **37 cases** and completed with **31 passed, 4 xfailed, and 2 xpassed**, with no unexpected failures or skipped tests. Both negation cases and two neutral-identity cases were expected failures; the other two identity cases passed despite their `xfail` markers. The inference latency test passed.

![Pytest execution results](assets/pytest-results.png)
