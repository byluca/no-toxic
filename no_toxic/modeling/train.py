import json
import os
import pickle
import sys
import time

import dagshub
from hydra.utils import instantiate
import mlflow
import numpy as np
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import precision_recall_curve

from no_toxic import config
from no_toxic.featurization import load_features
from no_toxic.modeling.evaluate import apply_thresholds


def build_model(cfg: DictConfig):
    return instantiate(cfg.model.params)


def select_thresholds(y_true, y_prob, labels, target_recall=0.90):
    thresholds = {}
    for j, label in enumerate(labels):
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


def main(cfg: DictConfig) -> None:
    dagshub.init(
        repo_owner=cfg.mlflow.repo_owner,
        repo_name=cfg.mlflow.repo_name,
        mlflow=True,
    )

    labels = list(config.labels)
    os.makedirs(cfg.paths.models_dir, exist_ok=True)

    experiment = mlflow.set_experiment(cfg.mlflow.experiment_name)
    with open(cfg.mlflow.experiment_id_file, "w", encoding="utf-8") as fd:
        fd.write(experiment.experiment_id)

    X_train, y_train = load_features("train")
    X_val, y_val = load_features("val")
    sys.stderr.write(f"X train matrix size {X_train.shape}\n")
    sys.stderr.write(f"Y train matrix size {y_train.shape}\n")

    with mlflow.start_run(run_name=cfg.mlflow.run_name) as run:
        with open(cfg.mlflow.run_id_file, "w", encoding="utf-8") as fd:
            fd.write(run.info.run_id)

        mlflow.log_params({
            "model_type": cfg.model.name,
            **cfg.model.params.estimator,
            "target_recall": cfg.target_recall,
            "seed": cfg.seed,
        })

        model = build_model(cfg)
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        sys.stderr.write(f"Training completed in {train_time:.1f}s\n")

        with open(cfg.paths.model_file, "wb") as fd:
            pickle.dump(model, fd, pickle.HIGHEST_PROTOCOL)

        # Tune and save thresholds BEFORE logging the pyfunc wrapper
        p_val = model.predict_proba(X_val)
        thresholds = select_thresholds(
            y_val, p_val, labels=labels, target_recall=cfg.target_recall
        )
        with open(cfg.paths.thresholds_file, "w", encoding="utf-8") as fd:
            json.dump(thresholds, fd, indent=2)

        mlflow.pyfunc.log_model(
            name=f"tfidf-{cfg.model.name}",
            python_model="no_toxic/modeling/moderation_model.py",
            artifacts={
                "featurizer": str(config.featurizer),
                "model": cfg.paths.model_file,
                "thresholds": cfg.paths.thresholds_file,
            },
            model_config={"labels": labels, "target_recall": cfg.target_recall},
        )

        pred = apply_thresholds(p_val, thresholds, labels=labels)
        hold_rate = pred.any(axis=1).mean()
        recall_any = pred.any(axis=1)[y_val.any(axis=1)].mean()
        sys.stderr.write(
            f"Thresholds chosen on validation:\n{json.dumps(thresholds, indent=2)}\n"
        )
        sys.stderr.write(
            f"Validation -> held comments: {hold_rate:.1%} | 'at least one category' recall: {recall_any:.1%}\n"
        )

        mlflow.log_metrics({
            "train_time_s": train_time,
            "val_hold_rate": float(hold_rate),
            "val_recall_any": float(recall_any),
        })


if __name__ == "__main__":
    loaded_cfg = OmegaConf.load("params.yaml")
    main(loaded_cfg)