import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.multiclass import OneVsRestClassifier

from no_toxic import config
from no_toxic.featurization import load_features
from no_toxic.modeling.evaluate import apply_thresholds


def build_model():
    """One-vs-rest logistic regression: one independent binary classifier per category."""
    return OneVsRestClassifier(
        LogisticRegression(
            C=4.0,
            class_weight='balanced',
            solver='liblinear',
            max_iter=200,
        ),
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

    X_train, y_train = load_features('train')
    X_val, y_val = load_features('val')
    sys.stderr.write('X train matrix size {}\n'.format(X_train.shape))
    sys.stderr.write('Y train matrix size {}\n'.format(y_train.shape))

    # --- Training
    model = build_model()
    t0 = time.time()
    model.fit(X_train, y_train)
    sys.stderr.write('Training completed in {:.1f}s\n'.format(time.time() - t0))

    with open(config.model, 'wb') as fd:
        pickle.dump(model, fd, pickle.HIGHEST_PROTOCOL)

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
