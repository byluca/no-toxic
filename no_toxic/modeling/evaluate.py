import json
import os
import pickle
import re
import sys
import time

import dagshub
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from no_toxic import config
from no_toxic.featurization import clean_text, load_features, load_interim

dagshub.init(repo_owner='se4ai2627-uniba', repo_name='no-toxic', mlflow=True)

# Placeholder term lists, to be refined with the team (identity terms and regional slang)
SLICES = {
    'religion': ['muslim', 'muslims', 'islam', 'jewish', 'jew', 'jews', 'christian', 'christians', 'atheist'],
    'gender_orientation': ['gay', 'lesbian', 'homosexual', 'transgender', 'woman', 'women', 'feminist'],
    'ethnicity_nationality': ['black', 'white', 'asian', 'african', 'hispanic', 'arab', 'mexican', 'indian'],
    'regional_slang': ['innit', 'mate', 'bloody', "y'all", "ain't", 'gonna', 'wanna'],
}


# ------------------------------------------------------------------ Inference
def apply_thresholds(y_prob, thresholds):
    thr = np.array([thresholds[l] for l in config.labels])
    return (y_prob >= thr).astype(int)


def load_inference_artifacts():
    with open(config.featurizer, 'rb') as fd:
        featurizer = pickle.load(fd)
    with open(config.model, 'rb') as fd:
        model = pickle.load(fd)
    with open(config.thresholds) as fd:
        thresholds = json.load(fd)
    return featurizer, model, thresholds


def moderate_comment(text, featurizer, model, thresholds):
    x = featurizer.transform([clean_text(text)])
    probs = model.predict_proba(x)[0]
    flagged = [l for l, p in zip(config.labels, probs) if p >= thresholds[l]]
    return {
        'decision': 'hold_for_review' if flagged else 'publish',
        'flagged_labels': flagged,
        'probabilities': {l: round(float(p), 4) for l, p in zip(config.labels, probs)},
    }


# ----------------------------------------------------------------- Evaluation
def per_category_report(y_true, y_pred):
    rows = []
    for j, label in enumerate(config.labels):
        tn, fp, fn, tp = confusion_matrix(y_true[:, j], y_pred[:, j], labels=[0, 1]).ravel()
        p, r, f2, _ = precision_recall_fscore_support(
            y_true[:, j], y_pred[:, j], average='binary', beta=2.0, zero_division=0)
        rows.append({'label': label, 'support': int(tp + fn), 'precision': p, 'recall': r,
                     'f2': f2, 'FP': int(fp), 'FN': int(fn)})
    return pd.DataFrame(rows).set_index('label')


def slice_rates(true_any, pred_any):
    neg, pos = int((~true_any).sum()), int(true_any.sum())
    fpr = (pred_any & ~true_any).sum() / neg if neg else np.nan
    fnr = (~pred_any & true_any).sum() / pos if pos else np.nan
    return {'n': len(true_any), 'negatives': neg, 'positives': pos, 'FPR': fpr, 'FNR': fnr}


def fairness_report(test_df, true_any, pred_any):
    # Search the original text rather than the cleaned one, so the terms are matched as written
    text = test_df['comment_text'].str.lower()
    rows = {'GLOBAL': slice_rates(true_any, pred_any)}
    for name, terms in SLICES.items():
        pattern = r'\b(?:' + '|'.join(re.escape(t) for t in terms) + r')\b'
        mask = text.str.contains(pattern, regex=True).values
        rows[name] = slice_rates(true_any[mask], pred_any[mask])
    df = pd.DataFrame(rows).T.astype(float)
    df['FPR_ratio'] = df['FPR'] / df.loc['GLOBAL', 'FPR']
    df['FNR_ratio'] = df['FNR'] / df.loc['GLOBAL', 'FNR']
    return df


def measure_latency(texts, featurizer, model, thresholds, warmup=5):
    # The first calls include one-off initialization costs, so they are excluded
    for t in texts[:warmup]:
        moderate_comment(t, featurizer, model, thresholds)
    times = []
    for t in texts:
        t0 = time.perf_counter()
        moderate_comment(t, featurizer, model, thresholds)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {'mean_ms': float(times.mean()),
            'p95_ms': float(np.percentile(times, 95)),
            'p99_ms': float(np.percentile(times, 99))}


if __name__ == '__main__':
    os.makedirs(config.reports_dir, exist_ok=True)

    # --- MLflow setup: reopen the run created by train.py (same experiment, same run)
    if not os.path.exists(config.mlflow_run_id_file):
        sys.stderr.write('{} not found: run train.py first\n'.format(config.mlflow_run_id_file))
        sys.exit(1)
    with open(config.mlflow_run_id_file) as fd:
        run_id = fd.read().strip()

    with mlflow.start_run(run_id=run_id):
        featurizer, model, thresholds = load_inference_artifacts()
        X_test, y_test = load_features('test')

        # --- Per-category and comment-level metrics
        p_test = model.predict_proba(X_test)
        y_pred = apply_thresholds(p_test, thresholds)

        report = per_category_report(y_test, y_pred)
        sys.stderr.write('Per-category metrics:\n{}\n'.format(report.round(3).to_string()))

        true_any, pred_any = y_test.any(axis=1), y_pred.any(axis=1)
        summary = {
            'recall_any': float(pred_any[true_any].mean()),
            'hold_rate': float(pred_any.mean()),
            'fpr_any': float(pred_any[~true_any].mean()),
            'fnr_any': float((~pred_any[true_any]).mean()),
        }
        sys.stderr.write('Comment level (at least one category): {}\n'.format(
            {k: round(v, 4) for k, v in summary.items()}))

        # --- Fairness: FPR / FNR per slice
        test_proc = load_interim('test')
        fair = fairness_report(test_proc, true_any, pred_any)
        sys.stderr.write('Fairness slices:\n{}\n'.format(fair.round(3).to_string()))

        # --- Latency
        sample_texts = test_proc['comment_text'].sample(
            min(300, len(test_proc)), random_state=config.seed).tolist()
        latency = measure_latency(sample_texts, featurizer, model, thresholds)
        sys.stderr.write('Latency: {}\n'.format({k: round(v, 2) for k, v in latency.items()}))

        # --- Save reports
        report.to_csv(config.report_categories)
        fair.to_csv(config.report_fairness)

        # --- Metrics
        metrics = {'test_' + k: v for k, v in summary.items() if k != 'fnr_any'}
        for label, row in report.iterrows():
            for col in ('precision', 'recall', 'f2', 'FN'):
                metrics['test_{}_{}'.format(label, col)] = float(row[col])
        for slice_name, row in fair.iterrows():
            for col in ('FPR', 'FNR'):
                metrics['fairness_{}_{}'.format(slice_name, col)] = float(row[col])
        metrics['latency_p95_ms'] = latency['p95_ms']
        # NaN values (e.g. empty slices) are not logged
        mlflow.log_metrics({k: v for k, v in metrics.items() if not np.isnan(v)})