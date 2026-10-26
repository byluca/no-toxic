import json
import os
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

dagshub.init(repo_owner='se4ai2627-uniba', repo_name='no-toxic', mlflow=True)

MODEL_PARAMS = {
    'C': 4.0,
    'class_weight': 'balanced',
    'solver': 'liblinear',
    'max_iter': 200,
}

def build_model():
    """One-vs-rest logistic regression: one independent binary classifier per category."""
    return OneVsRestClassifier(
        LogisticRegression(**MODEL_PARAMS),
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
    os.makedirs(config.models_dir, exist_ok=True)

    # --- MLflow setup: the experiment id is saved in a git-ignored file,
    #     so that the following scripts (evaluate.py) log into the same experiment
    experiment = mlflow.set_experiment(config.mlflow_experiment_name)
    with open(config.mlflow_experiment_id_file, 'w') as fd:
        fd.write(experiment.experiment_id)

    X_train, y_train = load_features('train')
    X_val, y_val = load_features('val')
    sys.stderr.write('X train matrix size {}\n'.format(X_train.shape))
    sys.stderr.write('Y train matrix size {}\n'.format(y_train.shape))

    run = mlflow.start_run(run_name="trial_demo")
    # The run id is saved in a git-ignored file so that evaluate.py continues the same run
    with open(config.mlflow_run_id_file, 'w') as fd:
        fd.write(run.info.run_id)

    # --- Parameters
    mlflow.log_params({
        'algorithm_type': 'OneVsRest(LogisticRegression)',
        **MODEL_PARAMS,
        'target_recall': config.target_recall,
        'seed': config.seed,
    })

    # --- Training
    model = build_model()
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    sys.stderr.write('Training completed in {:.1f}s\n'.format(train_time))

    with open(config.model, 'wb') as fd:
        pickle.dump(model, fd, pickle.HIGHEST_PROTOCOL)

    # --- Model
    mlflow.sklearn.log_model(model, name='model_demo')

    # --- Threshold selection on the validation set
    p_val = model.predict_proba(X_val)
    thresholds = select_thresholds(y_val, p_val)
    with open(config.thresholds, 'w') as fd:
        json.dump(thresholds, fd, indent=2)

    pred = apply_thresholds(p_val, thresholds)
    hold_rate = pred.any(axis=1).mean()
    recall_any = pred.any(axis=1)[y_val.any(axis=1)].mean()
    sys.stderr.write('Thresholds chosen on validation:\n{}\n'.format(json.dumps(thresholds, indent=2)))
    sys.stderr.write("Validation -> held comments: {:.1%} | 'at least one category' recall: {:.1%}\n".format(
        hold_rate, recall_any))

    # --- Metrics
    mlflow.log_metrics({
        'train_time_s': train_time,
        'val_hold_rate': float(hold_rate),
        'val_recall_any': float(recall_any),
    })

    # The run stays open for evaluate.py only if it is resumed: end it here
    mlflow.end_run()