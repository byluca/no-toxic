import json
import os
from pathlib import Path
import pickle
import sys
import time

import dagshub
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.multiclass import OneVsRestClassifier

from no_toxic import config
from no_toxic.featurization import load_features
from no_toxic.modeling.evaluate import apply_thresholds

def build_model(model_params):
    """One-vs-rest logistic regression: one independent binary classifier per category."""
    return OneVsRestClassifier(
        LogisticRegression(**model_params),
        n_jobs=-1,
    )


def select_thresholds(y_true, y_prob, target_recall=config.target_recall):
    thresholds = {}
    for j, label in enumerate(config.labels):
        prec, rec, thr = precision_recall_curve(y_true[:, j], y_prob[:, j])
        # precision and recall have one more element than thr, so drop the last one
        prec, rec = prec[:-1], rec[:-1]
        ok = rec >= target_recall
        if ok.any():
            # Among the thresholds that meet the recall target, keep the most precise one
            idx = np.where(ok)[0][np.argmax(prec[ok])]
        else:
            # F2 weighs recall twice as much as precision; 1e-12 avoids division by zero
            f2 = 5 * prec * rec / (4 * prec + rec + 1e-12)
            idx = int(np.argmax(f2))
        thresholds[label] = float(thr[idx])
    return thresholds


if __name__ == '__main__':
    dagshub.init(repo_owner='se4ai2627-uniba', repo_name='no-toxic', mlflow=True)

    MODEL_PARAMS = {
        'C': config.C,
        'class_weight': config.class_weight,
        'solver': config.solver,
        'max_iter': config.max_iter,
    }
    os.makedirs(config.models_dir, exist_ok=True)

    experiment = mlflow.set_experiment(config.mlflow_experiment_name)
    with open(config.mlflow_experiment_id_file, 'w') as fd:
        fd.write(experiment.experiment_id)

    X_train, y_train = load_features('train')
    X_val, y_val = load_features('val')
    sys.stderr.write(f'X train matrix size {X_train.shape}\n')
    sys.stderr.write(f'Y train matrix size {y_train.shape}\n')

    run = mlflow.start_run(run_name=config.run_name)
    with open(config.mlflow_run_id_file, 'w') as fd:
        fd.write(run.info.run_id)

    mlflow.log_params({
        'algorithm_type': 'OneVsRest(LogisticRegression)',
        **MODEL_PARAMS,
        'target_recall': config.target_recall,
        'seed': config.seed,
    })

    model = build_model(MODEL_PARAMS)
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    sys.stderr.write(f'Training completed in {train_time:.1f}s\n')

    with open(config.model, 'wb') as fd:
        pickle.dump(model, fd, pickle.HIGHEST_PROTOCOL)

    mlflow.pyfunc.log_model(
        name=config.model_name,
        python_model=str(Path(__file__).with_name('moderation_model.py')),
        artifacts={
            'featurizer': config.featurizer,
            'model': config.model,
            'thresholds': config.thresholds,
        },
        model_config={'labels': config.labels, 'target_recall': config.target_recall},
    )

    p_val = model.predict_proba(X_val)
    thresholds = select_thresholds(y_val, p_val)
    with open(config.thresholds, 'w') as fd:
        json.dump(thresholds, fd, indent=2)

    pred = apply_thresholds(p_val, thresholds)
    hold_rate = pred.any(axis=1).mean()
    recall_any = pred.any(axis=1)[y_val.any(axis=1)].mean()
    sys.stderr.write(f'Thresholds chosen on validation:\n{json.dumps(thresholds, indent=2)}\n')
    sys.stderr.write(f"Validation -> held comments: {hold_rate:.1%} | 'at least one category' recall: {recall_any:.1%}\n")

    mlflow.log_metrics({
        'train_time_s': train_time,
        'val_hold_rate': float(hold_rate),
        'val_recall_any': float(recall_any),
    })

    mlflow.end_run()