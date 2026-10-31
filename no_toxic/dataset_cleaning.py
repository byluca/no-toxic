import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from no_toxic import config
from no_toxic.featurization import clean_text


def find_data_file(name):
    # The pattern also matches zipped files such as train.csv.zip
    pattern = os.path.join(config.raw_dir, '**', name + '.csv*')
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        sys.stderr.write('{}.csv not found under {}\n'.format(name, config.raw_dir))
        sys.exit(1)
    return matches[0]


def load_raw_data():
    train = pd.read_csv(find_data_file('train'))
    test = pd.read_csv(find_data_file('test'))
    test_labels = pd.read_csv(find_data_file('test_labels'))

    train['comment_text'] = train['comment_text'].fillna('')
    test['comment_text'] = test['comment_text'].fillna('')

    test = test.merge(test_labels, on='id', how='inner')
    n_before = len(test)
    test = test[(test[config.labels] != -1).all(axis=1)].reset_index(drop=True)
    sys.stderr.write('Train: {} | Labeled test: {} (dropped {} with label -1)\n'.format(
        len(train), len(test), n_before - len(test)))
    return train, test


def split_train_val(train, val_size=0.15):
    # Stratify on the full label combination. Combinations seen fewer than 5 times
    # fall back to the 'toxic' label alone, otherwise train_test_split raises an error.
    codes = (train[config.labels].values * (2 ** np.arange(len(config.labels)))).sum(axis=1)
    codes = pd.Series(codes, index=train.index)
    freq = codes.map(codes.value_counts())
    strat = codes.where(freq >= 5, -1 - train['toxic'])
    tr, va = train_test_split(train, test_size=val_size, random_state=config.seed, stratify=strat)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def save_processed(df, name):
    """Add 'clean_text' next to the original 'comment_text' and save the split."""
    out = df.copy()
    out['clean_text'] = out['comment_text'].map(clean_text)
    output = os.path.join(config.interim_dir, name + '.csv')
    out.to_csv(output, index=False)
    sys.stderr.write('{}: saved {} ({} rows)\n'.format(name, output, len(out)))


if __name__ == '__main__':
    os.makedirs(config.interim_dir, exist_ok=True)

    train_raw, test_raw = load_raw_data()
    train_df, val_df = split_train_val(train_raw)
    sys.stderr.write('Split -> train: {} | val: {} | test: {}\n'.format(
        len(train_df), len(val_df), len(test_raw)))
    sys.stderr.write('Label prevalence (train):\n{}\n'.format(
        train_df[config.labels].mean().round(4).to_string()))

    save_processed(train_df, 'train')
    save_processed(val_df, 'val')
    save_processed(test_raw, 'test')

    sample = train_df.loc[train_df['toxic'] == 1, 'comment_text'].iloc[0]
    sys.stderr.write('ORIGINAL: {}\n'.format(sample[:200].replace('\n', ' ')))
    sys.stderr.write('CLEANED : {}\n'.format(clean_text(sample)[:200]))
