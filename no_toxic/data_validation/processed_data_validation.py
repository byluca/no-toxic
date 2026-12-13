from pathlib import Path
import sys

import great_expectations as gx
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from no_toxic import config
from no_toxic.data_validation.gx_runner import StageRunner

PROJECT_ROOT = ROOT
e = gx.expectations

def feature_path(split):
    return PROJECT_ROOT / config.processed_dir / f'X_{split}.npz'

def collect_metrics(split):
   
    X = sparse.load_npz(feature_path(split))
    rows, cols = X.shape
    negative_count = int(np.count_nonzero(X.data < 0))
    metrics = {
        'feature_ndim': X.ndim,
        'positive_shape': bool(rows > 0 and cols > 0),
        'csr_sparse': bool(sparse.isspmatrix_csr(X)),
        'feature_dtype': str(X.dtype),
        'negative_count': negative_count,
    }
    print(f'Feature shape: {X.shape}; dtype: {X.dtype}; negative values: {negative_count}')
    return pd.DataFrame([metrics])

def dataset_expectations():

    exact = lambda col, val: e.ExpectColumnValuesToBeInSet(column=col, value_set=[val])
    return [
        exact('feature_ndim', 2),
        exact('positive_shape', True),
        exact('csr_sparse', True),
        exact('feature_dtype', 'float64'),
        exact('negative_count', 0),
    ]


def main():
    runner = StageRunner('processed')
    for split in ('train', 'test', 'val'):
        audit = collect_metrics(split)
        runner.run(f'processed_{split}_data_suite', audit, dataset_expectations())
    return runner.finish()


if __name__ == '__main__':
    raise SystemExit(main())
