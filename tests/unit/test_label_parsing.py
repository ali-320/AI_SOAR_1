import pytest

from Preprocessing.preprocessor import parse_label


@pytest.mark.parametrize("value", ["1", 1, 1.0, "1.0", "true", True, "yes"])
def test_true_labels(value):
    assert parse_label(value) is True


@pytest.mark.parametrize("value", ["0", 0, 0.0, "0.0", "", "false", False, "nan", None])
def test_false_labels(value):
    assert parse_label(value) is False


@pytest.mark.parametrize("value", ["2", "maybe", 3.5])
def test_unknown_labels_raise(value):
    # Silently guessing would recreate the original bug.
    with pytest.raises(ValueError):
        parse_label(value)


def test_fixture_labels_are_not_all_false(beth_entries):
    evil = [entry["details"]["evil"] for entry in beth_entries]
    assert all(isinstance(value, bool) for value in evil)
    assert sum(evil) == 2, f"expected 2 evil rows, got {sum(evil)}"
    assert sum(entry["details"]["sus"] for entry in beth_entries) == 2


def test_float_labels_from_pandas_are_true(beth_entries):
    # Row index 2 is written as "1.0" in the CSV; comparing to "1" returned False.
    assert beth_entries[2]["details"]["evil"] is True
