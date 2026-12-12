from pathlib import Path
import sys

import great_expectations as gx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf

from no_toxic import config
from no_toxic.data_validation import custom_expectations as custom
from no_toxic.data_validation.gx_runner import StageRunner

LABELS = list(config.labels)
COLUMNS = ['id', 'comment_text', *LABELS, 'clean_text']
MIN_LENGTH_PASS = 0.99
MAX_LENGTH = 10000
e = gx.expectations

def dataset_expectations():
    
    expectations = [
        e.ExpectColumnValuesToNotBeNull(column='clean_text'),
        e.ExpectColumnValuesToBeOfType(column='clean_text', type_='str'),
        e.ExpectColumnValuesToMatchRegex(column='clean_text', regex=r"\A[a-z0-9 !?'*$@]*\Z"),
        e.ExpectColumnValuesToNotMatchRegex(column='clean_text', regex=r'\A | \Z| {2,}'),
        e.ExpectColumnValueLengthsToBeBetween(column='comment_text', min_value=1, max_value=MAX_LENGTH, mostly=MIN_LENGTH_PASS),
        e.ExpectColumnValueLengthsToBeBetween(column='clean_text', min_value=1, max_value=MAX_LENGTH, mostly=MIN_LENGTH_PASS),
    ]
    for label in LABELS:
        expectations.append(e.ExpectColumnDistinctValuesToEqualSet(column=label, value_set=[0, 1]))
    return expectations


def main():
    cfg = OmegaConf.load("params.yaml")
    custom.configure(LABELS, cfg.seed)
    runner = StageRunner('interim')
    for split in ('train', 'test', 'val'):
        path = ROOT / config.interim_dir / f'{split}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing; run uv run dvc repro preprocess.')
        df = pd.read_csv(path, dtype={'id': str}, keep_default_na=False)
        # Four text-only GX custom expectations evaluate clean_text, not raw comment_text.
        nlp = custom.custom_expectations()
        expectations = dataset_expectations() + [nlp[i] for i in (1, 2, 3, 4)]
        assert len(expectations) == 16, len(expectations)
        runner.run('interim_' + split + '_data', df, expectations)
    return runner.finish()

if __name__ == '__main__':
    raise SystemExit(main())
