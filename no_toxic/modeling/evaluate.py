import json
import os
import re
import sys
import time

import dagshub
import mlflow
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from no_toxic import config
from no_toxic.featurization import load_features, load_interim
from no_toxic.modeling.moderation_model import ModerationModel

# Placeholder term lists, to be refined with the team (identity terms and regional slang)
SLICES = {
    "religion": [
        "muslim",
        "muslims",
        "islam",
        "jewish",
        "jew",
        "jews",
        "christian",
        "christians",
        "atheist",
    ],
    "gender_orientation": [
        "gay",
        "lesbian",
        "homosexual",
        "transgender",
        "woman",
        "women",
        "feminist",
    ],
    "ethnicity_nationality": [
        "black",
        "white",
        "asian",
        "african",
        "hispanic",
        "arab",
        "mexican",
        "indian",
    ],
    "regional_slang": ["innit", "mate", "bloody", "y'all", "ain't", "gonna", "wanna"],
}


def build_moderation_model() -> ModerationModel:
    """Istanzia ModerationModel fuori dal contesto MLflow pyfunc per riutilizzarlo in valutazione."""
    mod = ModerationModel()
    with open(config.featurizer, "rb") as fd:
        mod.featurizer = __import__("pickle").load(fd)
    with open(config.model, "rb") as fd:
        mod.model = __import__("pickle").load(fd)
    with open(config.thresholds, encoding="utf-8") as fd:
        mod.thresholds = json.load(fd)
    mod.labels = list(config.labels)
    mod.target_recall = getattr(config, "target_recall", None)
    return mod


def apply_thresholds(y_prob, thresholds, labels=config.labels):
    thr = np.array([thresholds[l] for l in labels])
    return (y_prob >= thr).astype(int)


def per_category_report(y_true, y_pred, labels=config.labels):
    rows = []
    for j, label in enumerate(labels):
        _tn, fp, fn, tp = confusion_matrix(y_true[:, j], y_pred[:, j], labels=[0, 1]).ravel()
        p, r, f2, _ = precision_recall_fscore_support(
            y_true[:, j], y_pred[:, j], average="binary", beta=2.0, zero_division=0
        )
        rows.append(
            {
                "label": label,
                "support": int(tp + fn),
                "precision": p,
                "recall": r,
                "f2": f2,
                "FP": int(fp),
                "FN": int(fn),
            }
        )
    return pd.DataFrame(rows).set_index("label")


def slice_rates(true_any, pred_any):
    neg, pos = int((~true_any).sum()), int(true_any.sum())
    fpr = float((pred_any & ~true_any).sum() / neg) if neg else np.nan
    fnr = float((~pred_any & true_any).sum() / pos) if pos else np.nan
    return {"n": len(true_any), "negatives": neg, "positives": pos, "FPR": fpr, "FNR": fnr}


def fairness_report(test_df, true_any, pred_any):
    # Search the original text rather than the cleaned one, so the terms are matched as written
    text = test_df["comment_text"].str.lower()
    rows = {"GLOBAL": slice_rates(true_any, pred_any)}
    for name, terms in SLICES.items():
        pattern = r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b"
        mask = text.str.contains(pattern, regex=True).values
        rows[name] = slice_rates(true_any[mask], pred_any[mask])
    df = pd.DataFrame(rows).T.astype(float)
    df["FPR_ratio"] = df["FPR"] / df.loc["GLOBAL", "FPR"]
    df["FNR_ratio"] = df["FNR"] / df.loc["GLOBAL", "FNR"]
    return df


def measure_latency(texts, mod_model: ModerationModel, warmup=5):
    for t in texts[:warmup]:
        mod_model.predict([t])
    times = []
    for t in texts:
        t0 = time.perf_counter()
        mod_model.predict([t])
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


if __name__ == "__main__":
    dagshub.init(repo_owner="se4ai2627-uniba", repo_name="no-toxic", mlflow=True)
    os.makedirs(config.reports_dir, exist_ok=True)
    cfg = OmegaConf.load("params.yaml")

    if not os.path.exists(config.mlflow_run_id_file):
        sys.stderr.write(f"{config.mlflow_run_id_file} not found: run train.py first\n")
        sys.exit(1)
    with open(config.mlflow_run_id_file) as fd:
        run_id = fd.read().strip()

    with mlflow.start_run(run_id=run_id):
        mod_model = build_moderation_model()
        X_test, y_test = load_features("test")

        p_test = mod_model.model.predict_proba(X_test)
        y_pred = apply_thresholds(p_test, mod_model.thresholds, mod_model.labels)

        report = per_category_report(y_test, y_pred, mod_model.labels)
        sys.stderr.write(f"Per-category metrics:\n{report.round(3).to_string()}\n")

        true_any, pred_any = y_test.any(axis=1), y_pred.any(axis=1)
        global_rates = slice_rates(true_any, pred_any)
        summary = {
            "recall_any": float(pred_any[true_any].mean()),
            "hold_rate": float(pred_any.mean()),
            "fpr_any": global_rates["FPR"],
            "fnr_any": global_rates["FNR"],
        }
        sys.stderr.write(
            f"Comment level (at least one category): { ({k: round(v, 4) for k, v in summary.items()}) }\n"
        )

        test_proc = load_interim("test")
        fair = fairness_report(test_proc, true_any, pred_any)
        sys.stderr.write(f"Fairness slices:\n{fair.round(3).to_string()}\n")

        sample_texts = (
            test_proc["comment_text"]
            .sample(min(300, len(test_proc)), random_state=cfg.seed)
            .tolist()
        )
        latency = measure_latency(sample_texts, mod_model)
        sys.stderr.write(f"Latency: { ({k: round(v, 2) for k, v in latency.items()}) }\n")

        report.to_csv(config.report_categories)
        fair.to_csv(config.report_fairness)

        metrics = {"test_" + k: v for k, v in summary.items() if k != "fnr_any"}
        for label, row in report.iterrows():
            metrics[f"test_{label}_f2"] = float(row["f2"])
        metrics["latency_p95_ms"] = latency["p95_ms"]
        mlflow.log_metrics({k: v for k, v in metrics.items() if not np.isnan(v)})
