from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def distribution_summary(
    values: np.ndarray,
    quantiles: Iterable[float],
) -> dict[str, object]:
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distribution values must be a nonempty vector")
    requested = list(quantiles)
    measured = np.quantile(values.astype(np.float64, copy=False), requested)
    return {
        "count": int(values.size),
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "min": float(values.min()),
        "max": float(values.max()),
        "quantiles": {
            f"{100.0 * q:g}%": float(value)
            for q, value in zip(requested, measured, strict=True)
        },
    }


def density_at_threshold(
    nonforced_probabilities: np.ndarray,
    forced_starts: int,
    total_tokens: int,
    threshold: float,
) -> tuple[int, float]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0 <= forced_starts <= total_tokens:
        raise ValueError("invalid forced-start count")
    realized = forced_starts + int(np.count_nonzero(nonforced_probabilities >= threshold))
    return realized, realized / total_tokens


def threshold_density_curve(
    nonforced_probabilities: np.ndarray,
    forced_starts: int,
    total_tokens: int,
    thresholds: Iterable[float],
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        concepts, density = density_at_threshold(
            nonforced_probabilities, forced_starts, total_tokens, float(threshold)
        )
        rows.append(
            {
                "threshold": float(threshold),
                "concept_count": concepts,
                "density": density,
                "tokens_per_concept": total_tokens / concepts,
            }
        )
    return rows


def closest_threshold(
    nonforced_probabilities: np.ndarray,
    forced_starts: int,
    total_tokens: int,
    target_density: float,
) -> dict[str, float | int]:
    if not 0.0 < target_density <= 1.0:
        raise ValueError("target density must be in (0, 1]")
    values = np.sort(np.asarray(nonforced_probabilities, dtype=np.float32))
    desired_nonforced = int(round(target_density * total_tokens)) - forced_starts
    desired_nonforced = min(max(desired_nonforced, 0), int(values.size))
    rank = int(values.size) - desired_nonforced
    candidates = {0.0, 1.0}
    for index in range(max(rank - 4, 0), min(rank + 5, int(values.size))):
        value = float(values[index])
        if 0.0 <= value <= 1.0:
            candidates.add(value)
        just_above = float(
            np.nextafter(np.float32(value), np.float32(math.inf))
        )
        if 0.0 <= just_above <= 1.0:
            candidates.add(just_above)
    measured = []
    for threshold in sorted(candidates):
        concepts, density = density_at_threshold(values, forced_starts, total_tokens, threshold)
        measured.append(
            {
                "threshold": threshold,
                "concept_count": concepts,
                "density": density,
                "tokens_per_concept": total_tokens / concepts,
                "absolute_density_error": abs(density - target_density),
            }
        )
    return min(
        measured,
        key=lambda row: (
            round(float(row["absolute_density_error"]), 15),
            0 if float(row["density"]) >= target_density else 1,
            abs(float(row["threshold"]) - 0.5),
        ),
    )


def concept_lengths(boundaries: np.ndarray, valid_length: int) -> np.ndarray:
    starts = np.flatnonzero(np.asarray(boundaries, dtype=np.bool_)[:valid_length])
    if valid_length < 1 or starts.size == 0 or starts[0] != 0:
        raise ValueError("a valid sequence must begin with a concept start")
    return np.diff(np.append(starts, valid_length)).astype(np.int32, copy=False)
