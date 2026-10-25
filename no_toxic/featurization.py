import os
import pickle
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from no_toxic import config

# Compiled once for speed. NOT_ALLOWED_RE keeps letters, digits, whitespace and ! ? ' * $ @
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

    sys.stderr.write('Features: {} | train {} | val {} | test {}\n'.format(
        X_train.shape[1], X_train.shape, X_val.shape, X_test.shape))
