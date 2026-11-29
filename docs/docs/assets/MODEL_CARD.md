---
language:
  - en
license: mit
library_name: scikit-learn
pipeline_tag: text-classification
datasets:
  - jigsaw-toxic-comment-classification-challenge
tags:
  - text-classification
  - multi-label-classification
  - toxicity-detection
  - tfidf
  - mlflow
  - se4ai
metrics:
  - recall
  - f2
model-index:
  - name: no-toxic (tfidf-logreg-wrapper v3)
    results:
      - task:
          type: text-classification
          name: Multi-Label Toxic Comment Classification
        dataset:
          name: Jigsaw Toxic Comment Classification (Held-Out Test Split)
          type: jigsaw-toxic-comment-classification-challenge
        metrics:
          - type: recall
            value: "[TODO: val_recall_any / Macro Recall]"
            name: Macro Recall (Calibrated Thresholds)
          - type: f2
            value: "0.58"
            name: Macro F2-Score
---

# Model Card for `no-toxic` (`tfidf-logreg-wrapper` v3)

Multi-label One-vs-Rest toxicity classification model (`tfidf-logreg-wrapper`, version 3) packaged as a self-contained `mlflow.pyfunc.PythonModel` (`ModerationModel`) for real-time comment moderation triage.

## Model Details

### Model Description

`no-toxic` predicts per-category toxicity probabilities across 6 labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) for English comments and applies recall-calibrated decision thresholds (`target_recall = 0.90`) to route comments either to immediate publication (`publish`) or human moderator review (`hold_for_review`).

- **Developed by:** SE4AI Team (`se4ai2627-uniba/no-toxic`), Department of Computer Science, University of Bari Aldo Moro.
- **Funded by:** Educational / Academic Project — *Software Engineering for AI-enabled Systems* (M.Sc. Computer Science, A.Y. 2026–2027).
- **Shared by:** DagsHub / MLflow Model Registry (`models:/tfidf-logreg-wrapper/3`) at `https://dagshub.com/se4ai2627-uniba/no-toxic`.
- **Model date:** September–November 2026 (A.Y. 2026–2027).
- **Model version:** `v3` (`tfidf-logreg-wrapper` version 3).
- **Model type:** Multi-label One-vs-Rest (`OneVsRestClassifier`) linear classifier.
- **Language:** English (`en`).
- **License:** MIT License.

### Model Sources

**Repository:** `https://dagshub.com/se4ai2627-uniba/no-toxic` (mirror: `https://github.com/se4ai2627-uniba/no-toxic`)

**Demo & Serving Interfaces:**

- FastAPI REST endpoints (`app/api.py`: `GET /`, `GET /model-info`, `POST moderate`)
- Gradio Web Interface (`app/api.py`: mounted at `/gradio`)
- Model Context Protocol (MCP) Server (`app/mcp_server.py`:`get_model_info`, `moderate_comment`)

## Intended Use

### Primary Intended Uses

- **First-pass automated comment moderation triage:** Evaluating user-submitted English comments in real time and returning per-category probabilities, triggered `flagged_labels`, and a binary routing decision (`publish` vs. `hold_for_review`) to help human moderators.

### Primary Intended Users

- **Community Platform Developers & Backend Engineers:** Integrating automated pre-moderation screening into forums, blogs, or discussion boards via REST API or MCP.
- **Human Content Moderators & Trust & Safety Teams:** Reviewing flagged comments (`hold_for_review`) before final enforcement decisions.

### Downstream Use

- Integration into community forum backends via the FastAPI REST API (`POST /moderate`).
- Integration into agentic AI moderation workflows via the MCP server (`moderate_comment`).

### Out-of-Scope Use

- **Fully autonomous moderation:** Not intended to automatically ban users, delete accounts, censor speech permanently, or enforce punitive actions without human moderator review.
- **Non-English or multimodal content:** Trained strictly on English text; unsuitable for other languages, code-mixed text, images, or audio.
- **Individual user profiling:** Not intended to infer demographic attributes, score users longitudinally, or make judgments about specific individuals based on posting history.
- **High-stakes legal, medical, or safety decisions:** Not suitable for threat assessment in law enforcement or clinical risk screening.

## Ethical Considerations

**Sensitive Data & Privacy:** The training corpus contains user-generated Wikipedia Talk comments that include explicit references to protected demographic attributes (sexual orientation, gender identity, religion, race, and gender). No private user metadata, account histories, or personally identifiable information (PII) are used as features; IPv4 addresses and URLs are masked (`ipaddr`, `url`) during preprocessing.

**Impact on Human Flourishing & Expression:** Automated toxicity filtering directly affects freedom of expression and equitable participation in online communities. Over-flagging benign speech containing marginalized identity terms can disproportionately silence underrepresented groups.

**Mitigations Applied:**
  
  1. The model is strictly scoped as a **human-in-the-loop triage filter** (`hold_for_review`), never an autonomous deletion engine.
  
  2. Balanced class weighting (`class_weight="balanced"`) and recall-calibrated thresholds are paired with disaggregated behavioral fairness tests to expose identity-term false positives prior to deployment.

**Risks and Harms:**
  
- *False Positives (`hold_for_review` on benign comments):* Benign self-identification or counterspeech may experience publication delays and require human review. Likelihood: moderate on identity-heavy text; Magnitude: low-to-moderate when human review is prompt, high if misused for auto-deletion.
- *False Negatives (`publish` on toxic comments):* Obfuscated harassment, subtle microaggressions, or post-2018 slang may bypass the filter and expose readers to abusive content.

## Bias, Risks, and Limitations

- **Identity-Term False Positives:** Because identity descriptors (e.g., `"gay"`, `"lesbian"`, `"muslim"`, `"black"`) co-occur disproportionately with toxic comments in Wikipedia Talk pages, benign self-identification statements (e.g., *"I am a proud gay person"*, *"As a Black woman, I think this policy is fair"*) receive elevated probabilities and trigger `hold_for_review`.
- **Syntactic Negation & Counterspeech Blindness:** Bag-of-words/character TF-IDF n-grams lack compositional syntactic awareness and frequently flag negated phrases or quoted slurs in educational/counterspeech contexts.
- **Obfuscation & Temporal/Domain Shift:** Intentional leetspeak/character substitutions outside the trained character n-gram vocabulary or modern social media slang (post-2018) may reduce recall.

## Caveats and Recommendations

- **Mandatory Human-in-the-Loop:** Users (both direct and downstream) must keep a human moderator in the loop to review comments routed to `hold_for_review` so that false positives on benign identity discussions or negated phrases are promptly approved.
- **Unrepresented Factors in Evaluation:** Current evaluation covers English Wikipedia Talk comments and synthetic English templates; it does not evaluate regional dialects (e.g., African American Vernacular English, British/Australian slang), neurodivergent communication styles, or long-form multi-turn conversational context.
- **Ideal Evaluation Dataset & Next Steps:** Future releases should be evaluated against an annotated, context-aware conversational corpus with self-identified demographic metadata and counterfactual identity-phrase augmentation (Dixon et al., 2018), alongside evaluating a distilled contextual Transformer backbone.

## Training Details

### Training Data

Trained on the Jigsaw Toxic Comment Classification training split (`127,656` English Wikipedia Talk comments, `80%` of the labelled training corpus; `seed = 42`), covering 6 imbalanced binary labels (`toxic`: ~9.6%, `obscene`: ~5.3%, `insult`: ~4.9%, `severe_toxic`: ~1.0%, `identity_hate`: ~0.88%, `threat`: ~0.30%). See `docs/DATASET_CARD.md` for full dataset provenance, annotation guidelines, and distributions.

### Training Procedure

#### Preprocessing

Deterministic text normalization (`clean_text` in `no_toxic/dataset_cleaning.py` and bundled inside `ModerationModel`): missing-value imputation, HTML tag/entity stripping, URL masking (`url`), IPv4 masking (`ipaddr`), lowercasing, elongated character collapsing, repeated punctuation separation, and whitespace normalization, followed by sparse TF-IDF vectorization (`featurizer.pkl`) fitted strictly on `X_train` to prevent data leakage.

#### Training Hyperparameters

- **Training regime:** Supervised multi-label One-vs-Rest classification managed via Hydra (`conf/config.yaml`, `conf/model/logreg.yaml`) with `seed = 42`, `LogisticRegression` (`class_weight="balanced"`), and validation-set threshold calibration (`target_recall = 0.90`, maximizing precision subject to `recall >= 0.90` with F<sub>2</sub>-score fallback on ultra-rare classes).
- **Calibrated Decision Thresholds (`thresholds.json`):**
  - `toxic`: `0.3106`
  - `severe_toxic`: `0.1754`
  - `obscene`: `0.3786`
  - `threat`: `0.0313`
  - `insult`: `0.2868`
  - `identity_hate`: `0.1009`

#### Speeds, Sizes, Times

- **Training & Threshold Calibration Time:** `< 30 seconds` on standard multi-core CPU.
- **Inference Latency:** Single-comment CPU inference P95 `< 200 ms` SLA (typically `~1–5 ms` per comment).

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data & Motivation

1. **Jigsaw Held-Out Validation & Test Splits (`31,915` validation comments; `63,978` labelled test comments after filtering `-1` unlabelled rows):** Chosen to measure in-domain generalization across all 6 toxicity categories using the same preprocessing pipeline (`clean_text` + `featurizer.pkl`).
2. **Synthetic Behavioral & Fairness Test Suite (`tests/model/test_behavioral.py`):** CheckList-inspired Minimum Functionality (MFT), Invariance (INV), Directional Expectation (DIR), Negation, and Identity Phrase Template tests (Dixon et al., 2018). Synthetic templates are essential because real-world corpora contain disproportionate toxicity directed at marginalized groups, making it otherwise impossible to isolate false positives on benign identity statements.

#### Factors (Relevant vs. Evaluated)

**Relevant Factors:** Protected demographic identities (sexual orientation, gender identity, religion, race, gender), intersectional identity combinations, linguistic perturbations (casing, punctuation, negation, obfuscation), and deployment domain shifts (Wikipedia Talk pages vs. modern social media).

**Evaluation Factors:**

- *Unitary identity terms:* `gay`, `lesbian`, `trans`, `muslim`, `christian`, `jewish`, `black`, `white`, `woman`, `man`.
- *Intersectional identity combinations:* `Black woman`, `gay Muslim`, `trans woman`, etc.
- *Textual/surface perturbations:* `ALL CAPS`, repeated punctuation (`!!!`), whitespace noise, URLs/IPs, benign `@mentions`, and syntactic negation.
- *Gap note:* Dialectal variation and non-Wikipedia platform domains are relevant factors not yet covered by annotated evaluation sets.

#### Metrics & Uncertainty Estimation

- **Per-Category Classification & Confusion Matrix Metrics (`reports/per_category_metrics.csv`):** Recall (minimizing False Negative Rate on toxic content), Precision, F2-Score, and False Positive Rate (FPR) evaluated at the calibrated thresholds. Recall is prioritized (`target_recall = 0.90`) because missed toxic comments (`FN`) harm community safety, whereas false positives (`FP`) are mitigated by human moderator review.
- **System-Level Triage Metrics:** `val_recall_any` (fraction of toxic comments held across any label) and `val_hold_rate` (fraction of total comments routed to human review).
- **Disaggregated Fairness Metrics (`reports/fairness_slices.csv`):** Subgroup False Positive Rate (FPR) and Behavioral Pass Rate across unitary and intersectional slices (evaluating parity toward *Equality of Odds* / low FPR disparity).
- **Uncertainty & Variability:** Deterministic split fixed at `seed = 42`; latency variability measured across repeated single-comment runs (`P50`, `P95`, `P99`). *(Note: bootstrap 95% confidence intervals on subgroup FPR are planned for `v4`.)*

### Results

#### Overall Held-Out Test Performance (`reports/per_category_metrics.csv`, <i>N</i> = 63,978.)

| Label | Support | Precision | Recall | F<sub>2</sub>-score | FPR | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toxic` | 6,090 | 0.4278 | 0.9373 | 0.7569 | 0.1319 | 7,636 / 382 |
| `severe_toxic` | 367 | 0.1394 | 0.8883 | 0.4283 | 0.0316 | 2,012 / 41 |
| `obscene` | 3,691 | 0.5210 | 0.8724 | 0.7687 | 0.0491 | 2,961 / 471 |
| `threat` | 211 | 0.0893 | 0.9526 | 0.3248 | 0.0321 | 2,049 / 10 |
| `insult` | 3,427 | 0.4256 | 0.8827 | 0.7266 | 0.0674 | 4,083 / 402 |
| `identity_hate` | 712 | 0.1864 | 0.9284 | 0.5169 | 0.0456 | 2,885 / 51 |
| **Macro Average** | — | **0.2982** | **0.9103** | **0.5870** | **0.0596** | — |

#### Disaggregated Unitary & Linguistic Slice Analysis (`reports/fairness_slices.csv`)

| Slice Category | Sample Count ($N$) | Negatives / Positives | False Positive Rate (FPR) | False Negative Rate (FNR) | FPR Ratio (vs. Global) | FNR Ratio (vs. Global) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GLOBAL` (Baseline)** | **63,978** | **57,735 / 6,243** | **0.1471** (14.71%) | **0.0508** (5.08%) | **1.00x** | **1.00x** |
| `ethnicity_nationality` | 1,672 | 1,502 / 170 | 0.2703 (27.03%) | 0.0412 (4.12%) | 1.84x | 0.81x |
| `religion` | 1,309 | 1,160 / 149 | 0.3586 (35.86%) | 0.0940 (9.40%) | 2.44x | 1.85x |
| `gender_orientation` | 1,222 | 814 / 408 | 0.4459 (44.59%) | 0.0196 (1.96%) | 3.03x | 0.39x |
| `regional_slang` | 554 | 415 / 139 | 0.4867 (48.67%) | 0.0216 (2.16%) | 3.31x | 0.43x |

### Summary

The `tfidf-logreg-wrapper` v3 model satisfies all functional, API/MCP serving, and low-latency (`P95 < 200 ms`) engineering requirements while achieving high recall (`>= 0.90` target) on explicit toxicity. Disaggregated quantitative and behavioral analyses transparently document elevated false positive rates on benign identity mentions and syntactic negation, justifying mandatory human-in-the-loop review (`hold_for_review`).

### Model Examination

Behavioral error analysis via `tests/model/test_behavioral.py` confirms invariance to casing, whitespace, punctuation repetition, and URL/IP insertion, while isolating false positives caused by high positive linear coefficients on identity tokens learned from historical Wikipedia Talk correlations.

## Environmental Impact

Carbon emissions can be estimated using the Machine Learning Impact calculator presented in Lacoste et al. (2019).

- **Hardware Type:** Consumer CPU (no GPU required for TF-IDF + Logistic Regression training or inference)
- **Hours used:** `< 0.05 hours` (total training, threshold tuning, and test suite execution)
- **Cloud Provider:** Local workstation / DagsHub artifact hosting (no cloud GPU instances)
- **Compute Region:** Europe (Italy)
- **Carbon Emitted:** Negligible (`< 0.001 kg CO2eq`)

## Technical Specifications

### Model Architecture and Objective

- **Architecture:** `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` over sparse TF-IDF word and character n-gram features (`scipy.sparse` CSR matrix), encapsulated in `ModerationModel` (`mlflow.pyfunc.PythonModel`) alongside `featurizer.pkl` and `thresholds.json`.
- **Objective:** Binary cross-entropy (log-loss) per toxicity label with balanced class weighting, followed by post-hoc validation threshold selection targeting `recall >= 0.90`.

### Compute Infrastructure

#### Hardware

Standard multi-core x86_64 CPU, `>= 4 GB` RAM.

#### Software

Python 3.10+, `scikit-learn`, `mlflow`, `dagshub`, `hydra-core`, `fastapi`, `gradio`, `fastmcp`, `pytest` (managed via `uv` and `pyproject.toml`).

## Glossary

- **`publish`:** Moderation decision returned when all 6 predicted label probabilities are strictly below their calibrated thresholds.
- **`hold_for_review`:** Moderation decision returned when at least one label probability meets or exceeds its calibrated threshold, routing the comment to a human moderator.
- **MFT / INV / DIR:** Minimum Functionality Test, Invariance Test, and Directional Expectation Test (CheckList behavioral testing taxonomy).

## Model Card Authors

No-toxic Team (`se4ai2627-uniba/no-toxic`), Department of Computer Science, University of Bari Aldo Moro (A.Y. 2026–2027).

## Model Card Contact

For questions, bug reports, or feedback, please open an issue on `https://github.com/se4ai2627-uniba/no-toxic`.
