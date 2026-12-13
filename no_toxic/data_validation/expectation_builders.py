import great_expectations as gx

from no_toxic.data_validation.custom_expectations import (
    ExpectLabelSentinelConsistency,
    ExpectTestLabelIdsToMatch,
    ExpectTestLabelRowCountToMatch,
    ExpectTrainTestIdsToBeDisjoint,
)

e = gx.expectations
LABELS = ()
def configure(labels):
    global LABELS
    LABELS = list(labels)

def raw_train_expectations():
    columns = ["id", "comment_text", *LABELS]
    expectations = [
        e.ExpectTableRowCountToBeBetween(min_value=1),
        e.ExpectTableColumnsToMatchSet(column_set=columns, exact_match=True),
        e.ExpectColumnValuesToNotBeNull(column="id"),
        e.ExpectColumnValuesToBeUnique(column="id"),
        e.ExpectColumnValuesToMatchRegex(column="id", regex=r"\A[0-9a-f]{16}\Z"),
    ]
    expectations.extend([
        e.ExpectColumnValuesToNotBeNull(column="comment_text"),
        e.ExpectColumnValuesToBeOfType(column="comment_text", type_="str"),
        e.ExpectColumnValueLengthsToBeBetween(column="comment_text", min_value=1,
                                              max_value=10000, mostly=0.99),
    ])
    for label in LABELS:
        expectations.extend([
            e.ExpectColumnValuesToNotBeNull(column=label),
            e.ExpectColumnValuesToBeOfType(column=label, type_="int64"),
            e.ExpectColumnDistinctValuesToEqualSet(column=label, value_set=[0, 1]),
        ])
    for label in LABELS:
        expectations.append(e.ExpectColumnMeanToBeBetween(
            column=label, min_value=0.001, max_value=0.20))
    return expectations


def raw_test_expectations():
    columns = ["id", "comment_text"]
    expectations = [
        e.ExpectTableRowCountToBeBetween(min_value=1),
        e.ExpectTableColumnsToMatchSet(column_set=columns, exact_match=True),
        e.ExpectColumnValuesToNotBeNull(column="id"),
        e.ExpectColumnValuesToBeUnique(column="id"),
        e.ExpectColumnValuesToMatchRegex(column="id", regex=r"\A[0-9a-f]{16}\Z"),
    ]
    expectations.extend([
        e.ExpectColumnValuesToNotBeNull(column="comment_text"),
        e.ExpectColumnValuesToBeOfType(column="comment_text", type_="str"),
        e.ExpectColumnValueLengthsToBeBetween(column="comment_text", min_value=1,
                                              max_value=10000, mostly=0.99),
    ])
    expectations.extend([ExpectTrainTestIdsToBeDisjoint()])
    return expectations


def raw_test_labels_expectations():
    columns = ["id", *LABELS]
    expectations = [
        e.ExpectTableRowCountToBeBetween(min_value=1),
        e.ExpectTableColumnsToMatchSet(column_set=columns, exact_match=True),
        e.ExpectColumnValuesToNotBeNull(column="id"),
        e.ExpectColumnValuesToBeUnique(column="id"),
        e.ExpectColumnValuesToMatchRegex(column="id", regex=r"\A[0-9a-f]{16}\Z"),
    ]
    for label in LABELS:
        expectations.extend([
            e.ExpectColumnValuesToNotBeNull(column=label),
            e.ExpectColumnValuesToBeOfType(column=label, type_="int64"),
            e.ExpectColumnDistinctValuesToEqualSet(column=label, value_set=[-1, 0, 1]),
        ])
    expectations.extend([ExpectTestLabelIdsToMatch(), ExpectTestLabelRowCountToMatch(), ExpectLabelSentinelConsistency()])
    return expectations

