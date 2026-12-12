import json
import pickle
import re
from typing import Any
import unicodedata

import mlflow
from mlflow.models import set_model
import pandas as pd

URL_RE = re.compile(r'(?:https?://|www\.)\S+')
IP_RE = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')
HTML_RE = re.compile(r'<[^>]+>')
REPEAT_RE = re.compile(r'(.)\1{2,}')
NOT_ALLOWED_RE = re.compile(r"[^a-z0-9\s!?'*$@]")
SPACE_RE = re.compile(r'\s+')

def clean_text(text):
    text = unicodedata.normalize('NFKC', str(text)).lower()
    text = URL_RE.sub(' url ', text)
    text = IP_RE.sub(' ipaddr ', text)
    text = HTML_RE.sub(' ', text)
    text = REPEAT_RE.sub(r'\1\1', text)
    text = NOT_ALLOWED_RE.sub(' ', text)
    return SPACE_RE.sub(' ', text).strip()

class ModerationModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["featurizer"], "rb") as fd:
            self.featurizer = pickle.load(fd)
        with open(context.artifacts["model"], "rb") as fd:
            self.model = pickle.load(fd)
        with open(context.artifacts["thresholds"], encoding="utf-8") as fd:
            self.thresholds = json.load(fd)
        cfg = context.model_config
        self.labels = list(cfg["labels"])
        self.target_recall = cfg["target_recall"]

    def describe(self) -> dict:
        return {"labels": self.labels, "thresholds": self.thresholds,
                "target_recall": self.target_recall}

    def predict(self, model_input: list[str]) -> list[dict[str, str | list[str] | dict[str, float]]]:
        texts = (model_input["text"].tolist()
                 if isinstance(model_input, pd.DataFrame) else list(model_input))
        cleaned = [clean_text(t) for t in texts]
        probs = self.model.predict_proba(self.featurizer.transform(cleaned))
        out = []
        for c, row in zip(cleaned, probs):
            flagged = [l for l, p in zip(self.labels, row)
                       if float(p) >= float(self.thresholds[l])]
            out.append({
                "cleaned_text": c,
                "decision": "hold_for_review" if flagged else "publish",
                "flagged_labels": flagged,
                "probabilities": {l: round(float(p), 4) for l, p in zip(self.labels, row)},
            })
        return out


set_model(ModerationModel())