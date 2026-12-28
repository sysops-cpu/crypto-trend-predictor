"""Reproduce a time leakage error on a synthetic random walk.

Uses only Python's standard library. Never connects to a price service.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Observation:
    anchor: int
    available: int
    label_end: int
    feature: float
    label: int


def walk(seed=1729, steps=2400):
    rng = Random(seed)
    levels = [0]
    for _ in range(steps):
        levels.append(levels[-1] + rng.choice((-1, 1)))
    return levels


def windows(levels, *, history=9, horizon=5, centered=False):
    if history < 2 or horizon < 1 or history + horizon >= len(levels):
        raise ValueError("Provide valid history and horizon lengths")
    shift = history // 2 if centered else 0
    for i in range(history, len(levels) - max(horizon, shift)):
        end = i + shift
        yield Observation(
            i,
            end,
            i + horizon,
            levels[end] - levels[end - history],
            int(levels[i + horizon] > levels[i]),
        )


def partition(rows, cutoff):
    """Fit immediately before the first evaluation timestamp."""
    keep = [r for r in rows if r.label_end < cutoff]
    pending = [r for r in rows if r.anchor < cutoff <= r.label_end]
    test = [r for r in rows if r.anchor >= cutoff]
    if not keep or not test:
        raise ValueError("Need history and evaluation examples")
    return keep, pending, test


def audit(train, test):
    if not train or not test:
        raise ValueError("Empty partition")
    start = min(r.anchor for r in test)
    return {
        "training_labels_crossing_cutoff": sum(r.label_end >= start for r in train),
        "late_features": sum(r.available > r.anchor for r in [*train, *test]),
    }


def quality(train, test):
    """Select a direction convention on the training set, then freeze it."""
    correct = sum((r.feature > 0) == r.label for r in train)
    direct = 2 * correct >= len(train)
    held = sum(((r.feature > 0) == direct) == r.label for r in test)
    return round(held / len(test), 4)


def evaluate(train, test):
    checks = audit(train, test)
    if any(checks.values()):
        raise ValueError("Feature or label timing failed")
    return quality(train, test)


def experiment(seed=1729, cutoff=1600):
    x = walk(seed)
    causal = list(windows(x))
    leaked = list(windows(x, centered=True))
    train, pending, test = partition(causal, cutoff)
    bad, _, future = partition(leaked, cutoff)
    return {
        "seed": seed,
        "cutoff": cutoff,
        "train": len(train),
        "excluded": len(pending),
        "test": len(test),
        "naive_split": audit(train + pending, test),
        "causal": {
            "audit": audit(train, test),
            "held_out_accuracy": evaluate(train, test),
        },
        "centered": {
            "audit": audit(bad, future),
            "invalid_accuracy_for_demonstration_only": quality(bad, future),
        },
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
