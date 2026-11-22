from collections import Counter
import string
from typing import ClassVar

from great_expectations.execution_engine import PandasExecutionEngine
from great_expectations.expectations.expectation import BatchExpectation
from great_expectations.expectations.metrics.metric_provider import metric_value
from great_expectations.expectations.metrics.table_metric_provider import TableMetricProvider
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

LABELS = ()
SEED = 42
PROPERTY_NAMES = ['character_length','word_count','average_word_length','vocabulary_richness','digit_ratio','alphabetic_ratio']
_raw_loader = None

def configure(labels, seed=42, raw_loader=None):
    global LABELS, SEED, _raw_loader
    LABELS = list(labels)
    SEED = seed
    _raw_loader = raw_loader

def load_raw_data(name):
    if _raw_loader is None:
        raise RuntimeError('Call custom_expectations.configure(raw_loader=...) first')
    return _raw_loader(name)

def text_properties(text):
    words = text.split()
    n = len(text)
    w = len(words)
    return {
        'character_length': n,
        'word_count': w,
        'average_word_length': sum(map(len, words)) / w if w else np.nan,
        'vocabulary_richness': len(set(words)) / w if w else np.nan,
        'digit_ratio': sum(c.isdigit() for c in text) / n if n else np.nan,
        'alphabetic_ratio': sum(c.isalpha() for c in text) / n if n else np.nan,
    }


def nlp_text_column(df):

    return 'clean_text' if 'clean_text' in df.columns else 'comment_text'

def conflicting_labels(df):
    column = nlp_text_column(df)
    data = df[[column, *LABELS]].dropna().copy()
    if data.empty:
        return None
    data['label_combination'] = list(map(tuple, data[LABELS].to_numpy()))
    counts = data.groupby(column)['label_combination'].transform('nunique')
    return float(counts.gt(1).mean())


def text_duplicates(df):
    texts = df[nlp_text_column(df)].dropna()
    return float(texts.duplicated(keep=False).mean()) if len(texts) else None


def frequent_substrings(df):
    texts = df[nlp_text_column(df)].dropna()
    if texts.empty:
        return None
    texts = texts.sample(n=min(10000, len(texts)), random_state=SEED)
    counts = Counter()
    for text in texts:
        words = text.split()
        substrings = {tuple(words[i:i+n]) for n in range(4, 7)
                      for i in range(len(words)-n+1)}
        counts.update(substrings)
    return float(max(counts.values(), default=0) / len(texts))


def special_characters(df):
    texts = df[nlp_text_column(df)].dropna()
    if texts.empty:
        return None
    allowed = set(string.punctuation)
    def ratio(text):
        return (sum(not (c.isalnum() or c.isspace() or c in allowed)
                    for c in text) / len(text)) if text else 0.0
    return float(texts.map(ratio).gt(0.10).mean())


def property_outliers(df):
    properties = pd.DataFrame([text_properties(t) for t in df[nlp_text_column(df)].dropna()],
                              columns=PROPERTY_NAMES)
    results, skipped = {}, {}
    for name in properties:
        values = properties[name].dropna()
        if len(values) < 10:
            skipped[name] = 'Insufficient samples'
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            skipped[name] = 'Zero IQR'
            continue
        lower, upper = q1 - 2*iqr, q3 + 2*iqr
        outliers = (values < lower) | (values > upper)
        results[name] = {'q1': float(q1), 'q3': float(q3), 'iqr': float(iqr),
                             'lower_bound': float(lower), 'upper_bound': float(upper),
                             'outlier_count': int(outliers.sum()), 'sample_count': len(values),
                             'outlier_ratio': float(outliers.mean())}
    return {'properties': results, 'skipped_properties': skipped}


def property_label_correlation(df):
    column = nlp_text_column(df)
    data = df[[column, *LABELS]].dropna()
    data = data.sample(n=min(100000, len(data)), random_state=SEED).reset_index(drop=True)
    properties = pd.DataFrame([text_properties(t) for t in data[column]], columns=PROPERTY_NAMES)
    results, skipped = {}, []
    for name in properties:
        results[name] = {}
        for label in LABELS:
            valid = properties[name].notna()
            X, y = properties.loc[valid, [name]], data.loc[valid, label]
            if not y.isin([0, 1]).all() or y.nunique() < 2 or y.value_counts().min() < 5:
                skipped.append(f'{name}: {label}')
                continue
            model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20,
                                           class_weight='balanced', random_state=SEED)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            ba = cross_val_score(model, X, y, cv=cv, scoring='balanced_accuracy', error_score='raise').mean()
            results[name][label] = float(max(0., 2*ba-1))
    return {'scores': results, 'skipped_relationships': skipped}


class TableConflictingLabelRatio(TableMetricProvider):
    metric_name = 'table.conflicting_label_ratio'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return conflicting_labels(df)


class ExpectConflictingLabelRatioToBeBelow(BatchExpectation):
    """Validate conflicting label ratio using the project-specific threshold."""
    max_value: float = 0.01
    metric_dependencies: ClassVar[tuple] = ('table.conflicting_label_ratio',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.conflicting_label_ratio']
        return {'success': value is not None and value <= self.max_value,
                'result': {'observed_value': value}}


class TableTextDuplicates(TableMetricProvider):
    metric_name = 'table.text_duplicate_ratio'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return text_duplicates(df)


class ExpectTextDuplicatesToBeBelow(BatchExpectation):
    """Validate text duplicate ratio using the project-specific threshold."""
    max_value: float = 0.02
    metric_dependencies: ClassVar[tuple] = ('table.text_duplicate_ratio',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.text_duplicate_ratio']
        return {'success': value is not None and value <= self.max_value,
                'result': {'observed_value': value}}


class TableFrequentSubstrings(TableMetricProvider):
    metric_name = 'table.frequent_substring_ratio'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return frequent_substrings(df)


class ExpectFrequentSubstringsToBeBelow(BatchExpectation):

    max_value: float = 0.05
    metric_dependencies: ClassVar[tuple] = ('table.frequent_substring_ratio',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.frequent_substring_ratio']
        return {'success': value is not None and value < self.max_value,
                'result': {'observed_value': value}}


class TableSpecialCharactersRatio(TableMetricProvider):
    metric_name = 'table.special_characters_ratio'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return special_characters(df)


class ExpectSpecialCharactersRatioToBeBelow(BatchExpectation):

    max_value: float = 0.01
    metric_dependencies: ClassVar[tuple] = ('table.special_characters_ratio',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.special_characters_ratio']
        return {'success': value is not None and value <= self.max_value,
                'result': {'observed_value': value}}


class TableTextPropertyOutliers(TableMetricProvider):
    metric_name = 'table.text_property_outliers'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return property_outliers(df)


class ExpectTextPropertyOutliersToBeBelow(BatchExpectation):

    max_value: float = 0.1
    metric_dependencies: ClassVar[tuple] = ('table.text_property_outliers',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.text_property_outliers']
        ratios = [p['outlier_ratio'] for p in value['properties'].values()]
        observed = max(ratios) if ratios else None
        return {'success': observed is not None and observed <= self.max_value,
                'result': {'observed_value': observed, 'details': value}}


class TablePropertyLabelCorrelation(TableMetricProvider):
    metric_name = 'table.property_label_correlation'

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return property_label_correlation(df)


class ExpectPropertyLabelCorrelationToBeBelow(BatchExpectation):

    max_value: float = 0.3
    metric_dependencies: ClassVar[tuple] = ('table.property_label_correlation',)
    success_keys: ClassVar[tuple] = ('max_value',)

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics['table.property_label_correlation']
        scores = [s for row in value['scores'].values() for s in row.values()]
        observed = max(scores) if scores else None
        return {'success': observed is not None and observed <= self.max_value
                           and not value['skipped_relationships'],
                'result': {'observed_value': observed, 'details': value}}


def custom_expectations():
    return [
        ExpectConflictingLabelRatioToBeBelow(
            max_value=0.01,
            description="Conflicting label ratio for identical texts must be <= 1%.",
        ),
        ExpectTextDuplicatesToBeBelow(
            max_value=0.02,
            description="Exact duplicate text ratio must be <= 2%.",
        ),
        ExpectFrequentSubstringsToBeBelow(
            max_value=0.05,
            description="Most frequent 4-6 word n-gram ratio must be < 5%.",
        ),
        ExpectSpecialCharactersRatioToBeBelow(
            max_value=0.01,
            description="Texts with >10% non-standard special characters must be <= 1%.",
        ),
        ExpectTextPropertyOutliersToBeBelow(
            max_value=0.1,
            description="Outlier ratio across text properties must be <= 10%.",
        ),
        ExpectPropertyLabelCorrelationToBeBelow(
            max_value=0.3,
            description="Single surface text property predictability must be <= 0.30.",
        ),
    ]


class TableTrainTestIdOverlap(TableMetricProvider):
    metric_name = "table.train_test_id_overlap"

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        train = load_raw_data("train")
        if "id" not in df or "id" not in train:
            return None
        return len(set(df["id"].dropna()) & set(train["id"].dropna()))


class ExpectTrainTestIdsToBeDisjoint(BatchExpectation):

    metric_dependencies: ClassVar[tuple] = ("table.train_test_id_overlap",)
    success_keys: ClassVar[tuple] = ()

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics["table.train_test_id_overlap"]
        return {"success": value is not None and value == 0,
                "result": {"observed_value": value}}


class TableTestLabelIdDifference(TableMetricProvider):
    metric_name = "table.test_label_id_difference"

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        test = load_raw_data("test")
        if "id" not in df or "id" not in test:
            return None
        return len(set(df["id"].dropna()) ^ set(test["id"].dropna()))


class ExpectTestLabelIdsToMatch(BatchExpectation):

    metric_dependencies: ClassVar[tuple] = ("table.test_label_id_difference",)
    success_keys: ClassVar[tuple] = ()

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics["table.test_label_id_difference"]
        return {"success": value is not None and value == 0,
                "result": {"observed_value": value}}


class TableTestLabelRowCountDifference(TableMetricProvider):
    metric_name = "table.test_label_row_count_difference"

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        return abs(len(df) - len(load_raw_data("test")))


class ExpectTestLabelRowCountToMatch(BatchExpectation):

    metric_dependencies: ClassVar[tuple] = ("table.test_label_row_count_difference",)
    success_keys: ClassVar[tuple] = ()

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics["table.test_label_row_count_difference"]
        return {"success": value is not None and value == 0,
                "result": {"observed_value": value}}


class TableLabelSentinelViolations(TableMetricProvider):
    metric_name = "table.label_sentinel_violations"

    @metric_value(engine=PandasExecutionEngine)
    def _pandas(cls, execution_engine, metric_domain_kwargs, metric_value_kwargs,
                metrics, runtime_configuration):
        df = execution_engine.get_domain_records(domain_kwargs=metric_domain_kwargs)
        if not set(LABELS).issubset(df.columns):
            return None
        counts = df[LABELS].eq(-1).sum(axis=1)
        return int((~counts.isin([0, len(LABELS)])).sum())


class ExpectLabelSentinelConsistency(BatchExpectation):

    metric_dependencies: ClassVar[tuple] = ("table.label_sentinel_violations",)
    success_keys: ClassVar[tuple] = ()

    def _validate(self, metrics, runtime_configuration=None, execution_engine=None):
        value = metrics["table.label_sentinel_violations"]
        return {"success": value is not None and value == 0,
                "result": {"observed_value": value}}

