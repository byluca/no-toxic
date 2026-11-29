---
language:
  - en
license: cc0-1.0
size_categories:
  - 100K<n<1M
task_categories:
  - text-classification
task_ids:
  - multi-label-classification
tags:
  - toxicity-detection
  - content-moderation
  - wikipedia
  - jigsaw
  - se4ai
pretty_name: "Jigsaw Toxic Comment Classification"
---

# Dataset Card for Jigsaw Toxic Comment Classification

Cleaned, deterministically partitioned, and TF-IDF vectorized version of the **Jigsaw Toxic Comment Classification Challenge** dataset used to train, calibrate, and evaluate the `no-toxic` multi-label comment moderation pipeline.

## Dataset Details

### Dataset Description

This dataset contains English comments extracted from public Wikipedia Talk page edits, annotated by human raters across 6 non-mutually-exclusive toxicity categories (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`). Within the `no-toxic` MLOps pipeline, the raw Kaggle corpus is cleaned (`clean_text`), split into reproducible `train`, `val`, and `test` partitions, and transformed into sparse word and character n-gram TF-IDF matrices.

- **Curated by:** Conversation AI / Jigsaw & Wikimedia Foundation (original raw annotations); cleaned, split, and vectorized by the `no-toxic` SE4AI Team (`se4ai2627-uniba/no-toxic`).
- **Funded by:** Jigsaw / Google (original data collection).
- **Shared by:** Kaggle (`jigsaw-toxic-comment-classification-challenge`) and DagsHub / DVC (`se4ai2627-uniba/no-toxic`).
- **Language:** English (`en`).
- **License:** CC0 1.0 Universal (Public Domain Dedication) / Kaggle Competition Terms for research and educational use.

### Dataset Sources

- **Repository:** `https://dagshub.com/se4ai2627-uniba/no-toxic` (mirror: `https://github.com/se4ai2627-uniba/no-toxic`)
- **Paper:** Dixon et al. (2018), *"Measuring and Mitigating Unintended Bias in Text Classification"*, Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society (AIES '18).
- **Demo:** Interactive Gradio moderation demo served via `app/api.py` (`/gradio`).

## Uses

### Direct Use

- Training and evaluating multi-label supervised text classifiers for **first-pass comment moderation triage** (`publish` vs. `hold_for_review`).
- Calibrating per-category probability thresholds on the validation split to meet a high-recall target (`target_recall = 0.90`) prior to human moderator review.
- Benchmarking lexical/n-gram models (TF-IDF + Logistic Regression / Calibrated LinearSVC / Complement Naive Bayes) on behavioral and fairness slices.

### Out-of-Scope Use

- Training fully autonomous content deletion or user-banning engines without human-in-the-loop oversight.
- Evaluating or deploying models on non-English languages, code-mixed social media text, or spoken/multimodal content.
- Inferring demographic attributes or making judgments about individual comment authors.

## Dataset Structure

Each instance consists of a unique comment identifier (`id`), normalized comment text (`comment_text`), and 6 binary target indicators (`0` or `1`):

| Label | Definition | Positive Rate (Train) | Support / Positive Rate (Test, $N=63{,}978$) |
| :--- | :--- | :---: | :---: |
| `toxic` | Rude, disrespectful, or unreasonable comment likely to make someone leave a discussion | ~9.58% | 6,090 (9.52%) |
| `severe_toxic` | Very hateful, aggressive, or disrespectful comment | ~1.00% | 367 (0.57%) |
| `obscene` | Swear words, curse words, or other obscene/profane language | ~5.29% | 3,691 (5.77%) |
| `threat` | Intention to inflict pain, injury, or violence against an individual or group | ~0.30% | 211 (0.33%) |
| `insult` | Insulting, inflammatory, or negative comment towards a person or a group | ~4.94% | 3,427 (5.36%) |
| `identity_hate` | Negative or hateful comments targeting someone because of their identity (race, religion, gender, sexual orientation) | ~0.88% | 712 (1.11%) |

### Data Splits

The raw training set (`159,571` comments) is split deterministically (`seed = 42` in `no_toxic/dataset_cleaning.py`) into `train` (`80%`) and `val` (`20%`). The official Kaggle `test.csv` (`153,164` rows) is joined with `test_labels.csv` and filtered to exclude unlabelled entries (`-1` sentinel values across label columns), leaving `63,978` evaluated test samples (`6,243` positive on at least one label and `57,735` clean):

| Split | Artifacts (`data/interim/` & `data/processed/`) | Samples | Purpose |
| :--- | :--- | :---: | :--- |
| **Train** | `train.csv`, `X_train.npz`, `y_train.npy` | 127,656 | TF-IDF vocabulary fitting and One-vs-Rest classifier training |
| **Validation** | `val.csv`, `X_val.npz`, `y_val.npy` | 31,915 | Per-label threshold calibration (`target_recall = 0.90`) |
| **Test** | `test.csv`, `X_test.npz`, `y_test.npy` | 63,978 | Final held-out evaluation and fairness slice analysis |

## Dataset Creation

### Curation Rationale

Online discussion platforms require scalable pre-moderation triage tools to assist human moderators in flagging abusive comments while keeping inference latency low. The Jigsaw dataset provides large-scale multi-label human annotations distinguishing general toxicity from severe abuse, threats, and identity-based hate.

### Source Data

#### Data Collection and Processing

Comments originate from public English Wikipedia Talk page edits. In `no_toxic/dataset_cleaning.py` and `no_toxic/featurization.py`, every comment undergoes deterministic normalization (`clean_text`):

1. Missing values (`NaN`) are replaced with empty strings.
2. HTML tags (`<...>`) are stripped and HTML entities (`&amp;`, `&quot;`, etc.) are decoded.
3. URLs (`http://...`, `www...`) are replaced with the token `url`, and IPv4 addresses are masked as `ipaddr`.
4. Text is lowercased, elongated character sequences are collapsed (e.g., `nooooo` &rarr; `noo`), repeated punctuation is separated, and whitespace is normalized.
5. Normalized text is vectorized into sparse word and character n-gram TF-IDF matrices (`featurizer.pkl`, stored in `scipy.sparse` CSR `.npz` format) fitted **strictly on the training split** to prevent data leakage.

#### Who are the source data producers?

Registered and anonymous contributors editing English Wikipedia Talk pages.

### Annotations

#### Annotation process

Crowdsourced via CrowdFlower; multiple human raters annotated each comment across the 6 toxicity categories following Conversation AI / Jigsaw's annotation guidelines.

#### Who are the annotators?

CrowdFlower contributors recruited by Conversation AI / Jigsaw; individual annotator demographics are not released in the public dataset.

### Personal and Sensitive Information

Comments are sourced from public Wikipedia Talk pages and may contain public usernames, IP addresses (masked to `ipaddr` during preprocessing), or references to sensitive demographic categories (race, religion, gender, sexual orientation). No private user history or account metadata is included.

## Bias, Risks, and Limitations

- **Severe Class Imbalance:** Positive classes are heavily skewed (`toxic` ~9.6% vs. `threat` ~0.30% and `identity_hate` ~0.88% in train; `0.33%` and `1.11%` in test), which increases estimation variance on rare categories.
- **Identity-Term Spurious Correlations:** In Wikipedia Talk discussions, identity descriptors (e.g., `"gay"`, `"lesbian"`, `"muslim"`, `"black"`, `"jewish"`) co-occur disproportionately with toxic attacks. Models trained without counterfactual balancing exhibit elevated false-positive rates on benign statements mentioning protected identities.
- **Domain & Temporal Drift:** Collected prior to 2018 from Wikipedia discussions; online slang, regional slang, coded harassment, and community norms evolve over time.

## Recommendations

Users should be made aware of the risks, biases and limitations of the dataset:

- Pair this dataset with **synthetic identity-phrase templates** (following Dixon et al., 2018, and implemented in `tests/model/test_behavioral.py`) to audit false-positive disparities across unitary and intersectional demographic groups.
- Deploy models trained on this dataset strictly as **human-in-the-loop triage filters** (`hold_for_review`), never as autonomous censorship or user-banning systems.

## Citation

**BibTeX:**

```bibtex
@misc{jigsaw-toxic-comment-classification-challenge,
  author    = {Adams, CJ and Sorensen, Jeffrey and Elliott, Julia and Dixon, Lucas and McDonald, Mark and nithum and Cukierski, Will},
  title     = {Toxic Comment Classification Challenge},
  publisher = {Kaggle},
  year      = {2017},
  url       = {[https://kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge](https://kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge)}
}
```

**APA:**

Adams, C., Sorensen, J., Elliott, J., Dixon, L., McDonald, M., nithum, & Cukierski, W. (2017). *Toxic Comment Classification Challenge*. Kaggle. [https://kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge](https://kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge)

## Glossary

- **Multi-label Classification:** A classification setup where each comment can simultaneously belong to zero, one, or multiple toxicity categories.
- **Sentinel Value (`-1`):** Marker used in Kaggle's `test_labels.csv` to denote comments not used for official scoring, filtered out during preprocessing.
- **Triage Decision (`publish` vs. `hold_for_review`):** Two-tier moderation output where flagged comments are queued for human review rather than automatically deleted.

## More Information

Full preprocessing and featurization implementations are available in `no_toxic/dataset_cleaning.py` and `no_toxic/featurization.py`, verified by 17 unit tests in `tests/preprocessing_tests/`.

## Dataset Card Authors

No-toxic Team (`se4ai2627-uniba/no-toxic`), M.Sc. in Computer Science, University of Bari Aldo Moro (A.Y. 2026–2027).

## Dataset Card Contact

For questions or feedback regarding this dataset card, please open an issue on `https://github.com/se4ai2627-uniba/no-toxic`.
