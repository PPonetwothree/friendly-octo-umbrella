import pytest

from fraulice.features import registry
from fraulice.features import transaction  # noqa: F401  (registers features)


def test_default_set_excludes_after_txn():
    for name in registry.default_feature_set():
        assert registry.get(name).available_at != "after_txn"


def test_after_txn_features_exist_for_ablation():
    after = registry.select(("after_txn",), include_non_default=True)
    assert "balance_error_orig" in after and "log_orig_new_balance" in after


def test_non_default_feature_excluded_unless_requested():
    assert "day_index" not in registry.default_feature_set()
    assert "day_index" in registry.select(("at_txn",), include_non_default=True)


def test_unknown_availability_rejected():
    with pytest.raises(ValueError):
        registry.Feature("x", "g", "whenever", "bad")


def test_duplicate_registration_rejected():
    with pytest.raises(ValueError):
        registry.register(registry.get("log_amount"))
