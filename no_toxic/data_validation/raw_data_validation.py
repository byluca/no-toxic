from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf

from no_toxic import config
from no_toxic.data_validation import custom_expectations as custom
from no_toxic.data_validation import expectation_builders as builders
from no_toxic.data_validation.gx_runner import StageRunner

LABELS = list(config.labels)

def load_raw_data(name):
    path = ROOT / config.raw_dir / f'{name}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run uv run dvc pull first.')
    return pd.read_csv(path, dtype={'id': str}, keep_default_na=False, na_values=[''])

def main():
    cfg = OmegaConf.load("params.yaml")
    custom.configure(LABELS, cfg.seed, raw_loader=load_raw_data)
    builders.configure(LABELS)
    runner = StageRunner('raw')
    # Label-dependent NLP checks require the six labels, which raw test lacks.
    all_nlp = custom.custom_expectations()
    text_only_nlp = [all_nlp[i] for i in (1, 2, 3, 4)]
    for split, expectations in (
        ('train', builders.raw_train_expectations() + all_nlp),
        ('test', builders.raw_test_expectations() + text_only_nlp),
        ('test_labels', builders.raw_test_labels_expectations()),
    ):
        runner.run('raw_' + split, load_raw_data(split), expectations)
    return runner.finish()

if __name__ == '__main__':
    raise SystemExit(main())
