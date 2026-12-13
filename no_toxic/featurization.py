import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from no_toxic import config


def load_interim(name):
    # keep_default_na=False keeps empty texts as "" instead of turning them into NaN
    df = pd.read_csv(os.path.join(config.interim_dir, name + '.csv'), keep_default_na=False)
    df['clean_text'] = df['clean_text'].astype(str)
    return df


def build_featurizer():
    word = TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        min_df=3,
        max_features=200000,
        sublinear_tf=True,
        strip_accents='unicode',
    )
    char = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 5),
        min_df=5,
        max_features=300000,
        sublinear_tf=True,
    )
    return FeatureUnion([('word', word), ('char', char)])


def load_features(name):
    X = sparse.load_npz(os.path.join(config.processed_dir, 'X_' + name + '.npz')).tocsr()
    # Sorted, deduplicated indices avoid errors with read-only memory-mapped arrays
    X.sum_duplicates()
    y = np.load(os.path.join(config.processed_dir, 'y_' + name + '.npy'))
    return X, y


if __name__ == '__main__':
    os.makedirs(config.processed_dir, exist_ok=True)
    os.makedirs(config.models_dir, exist_ok=True)

    train, val, test = (load_interim(n) for n in ('train', 'val', 'test'))

    # Fitted on the train set only, then applied to validation and test (no leakage)
    featurizer = build_featurizer()
    X_train = featurizer.fit_transform(train['clean_text'])
    X_val = featurizer.transform(val['clean_text'])
    X_test = featurizer.transform(test['clean_text'])

    for name, X, df in (('train', X_train, train), ('val', X_val, val), ('test', X_test, test)):
        sparse.save_npz(os.path.join(config.processed_dir, 'X_' + name + '.npz'), X)
        np.save(os.path.join(config.processed_dir, 'y_' + name + '.npy'),
                df[config.labels].values.astype(int))

    with open(config.featurizer, 'wb') as fd:
        pickle.dump(featurizer, fd, pickle.HIGHEST_PROTOCOL)

    sys.stderr.write(f'Features: {X_train.shape[1]} | train {X_train.shape} | val {X_val.shape} | test {X_test.shape}\n')
