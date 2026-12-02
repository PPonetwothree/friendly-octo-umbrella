"""Feature registry: every feature declares *when* its information exists.

This is the main leakage guard (README section 6.2). A model asks the registry for a
feature set; the registry only returns features whose ``available_at`` class is
allowed. Nothing outside the registry may be used as a model input, and a test
checks that every column the feature builder writes is registered.

Availability classes:

``before_txn``  computed only from transactions in strictly earlier steps
``at_txn``      known when the transaction is authorised (amount, type, old balances)
``after_txn``   known only after it posts (new balances, values derived from them)

``default`` is a second switch for features that are leak-free but still unsuitable
as default inputs. ``day_index`` is the example: in a chronological split, test days
never occur in training, so a tree model can only learn "days seen so far", which
does not generalise forward in time.
"""
from __future__ import annotations

from dataclasses import dataclass

AVAILABILITY = ("before_txn", "at_txn", "after_txn")


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    available_at: str
    description: str
    default: bool = True

    def __post_init__(self) -> None:
        if self.available_at not in AVAILABILITY:
            raise ValueError(f"{self.name}: unknown availability {self.available_at!r}")


_REGISTRY: dict[str, Feature] = {}


def register(f: Feature) -> Feature:
    if f.name in _REGISTRY:
        raise ValueError(f"Feature {f.name} registered twice")
    _REGISTRY[f.name] = f
    return f


def all_features() -> dict[str, Feature]:
    return dict(_REGISTRY)


def get(name: str) -> Feature:
    return _REGISTRY[name]


def select(
    allowed_availability: tuple[str, ...] | list[str] = ("at_txn", "before_txn"),
    groups: tuple[str, ...] | list[str] | None = None,
    include_non_default: bool = False,
) -> list[str]:
    """Feature names a model may use, in registration order."""
    out = []
    for f in _REGISTRY.values():
        if f.available_at not in allowed_availability:
            continue
        if groups is not None and f.group not in groups:
            continue
        if not f.default and not include_non_default:
            continue
        out.append(f.name)
    return out


def default_feature_set() -> list[str]:
    """The feature set every default experiment uses. Never includes after_txn."""
    return select(("at_txn", "before_txn"))
