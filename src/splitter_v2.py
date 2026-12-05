"""Candidate V2 group-aware partition allocation (S04-ISS-07).

Pure in-memory allocation; this module does not write files or train models.
Run only with the validated, original record identifiers from data_loader.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .data_loader import (
    APPROVED_RANDOM_SEED,
    APPROVED_SPLIT_PROPORTIONS,
    model_predictor_columns,
    profile_keys,
    validate_record_identifiers,
)

PARTITIONS = ("train", "validation", "protected_test")
OBJECTIVE_WEIGHTS = {
    "size": 0.25,
    "target": 0.10,
    "sex": 0.075,
    "race": 0.075,
    "sex_target": 0.15,
    "race_target": 0.10,
    "profile_count": 0.15,
    "group_size_band": 0.10,
}
BAND_NAMES = ("1", "2", "3-5", "6-10", "11+")


def group_size_bands(sizes: np.ndarray) -> np.ndarray:
    """Map positive group sizes to zero-based approved band indices."""
    sizes = np.asarray(sizes)
    if np.any(sizes < 1) or np.any(sizes != np.floor(sizes)):
        raise ValueError("Group sizes must be positive integers.")
    return np.searchsorted([1, 2, 5, 10], sizes, side="left")


def target_sizes(n: int) -> np.ndarray:
    """Allocate integer row targets using the largest-remainder method."""
    if n < 3:
        raise ValueError("At least three records are required.")
    exact = n * np.array([APPROVED_SPLIT_PROPORTIONS[p] for p in PARTITIONS])
    counts = np.floor(exact).astype(np.int64)
    order = sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: n - int(counts.sum())]:
        counts[i] += 1
    if (counts == 0).any():
        raise ValueError("Dataset is too small for three nonempty target partitions.")
    return counts


def _group_digest(key: tuple[str, ...], seed: int) -> str:
    payload = json.dumps([seed, list(key)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _group_vectors(frame: pd.DataFrame, group_index: np.ndarray, n_groups: int,
                   target: str) -> tuple[np.ndarray, dict[str, slice]]:
    """Aggregate each observed category family into integer group counts."""
    y = frame[target].to_numpy()
    sex = frame["sex"].to_numpy()
    race = frame["race"].to_numpy()
    families = {
        "size": [np.ones(len(frame), dtype=bool)],
        "target": [y == v for v in sorted(set(y))],
        "sex": [sex == v for v in sorted(set(sex))],
        "race": [race == v for v in sorted(set(race))],
        "sex_target": [(sex == s) & (y == v) for s, v in sorted(set(zip(sex, y)))],
        "race_target": [(race == r) & (y == v) for r, v in sorted(set(zip(race, y)))],
    }
    blocks = []
    slices = {}
    offset = 0
    for name, masks in families.items():
        block = np.zeros((n_groups, len(masks)), dtype=np.int64)
        for j, mask in enumerate(masks):
            np.add.at(block[:, j], group_index, mask.astype(np.int64))
        blocks.append(block)
        slices[name] = slice(offset, offset + len(masks))
        offset += len(masks)
    # The original six families count observations. The new families count
    # indivisible predictor groups, once per group (not once per record).
    sizes = blocks[0][:, 0]
    bands = group_size_bands(sizes)
    blocks.append(np.ones((n_groups, 1), dtype=np.int64))
    slices["profile_count"] = slice(offset, offset + 1)
    offset += 1
    observed_bands = np.unique(bands)
    band_block = (bands[:, None] == observed_bands[None, :]).astype(np.int64)
    blocks.append(band_block)
    slices["group_size_band"] = slice(offset, offset + len(observed_bands))
    return np.concatenate(blocks, axis=1), slices


def allocate_groups(frame: pd.DataFrame, config: Mapping[str, Any]) -> pd.Series:
    """Return partition labels aligned with the input frame, without modifying it.

    The objective is the weighted mean normalized squared deviation across
    partitions and observed categories, including group counts and size bands.
    Whole groups are placed in descending
    size order; ties use a stable seeded digest and fixed partition order.
    Prefer capacity-fitting partitions; if none fits, minimize the objective
    over all partitions. Statistical balance is assessed separately, not assumed.
    """
    if type(config["random_seed"]) is not int or config["random_seed"] != APPROVED_RANDOM_SEED:
        raise ValueError("Expected integer seed 42.")
    if config["split"]["proportions"] != APPROVED_SPLIT_PROPORTIONS:
        raise ValueError("Expected approved 64/16/20 proportions.")
    predictors = model_predictor_columns(config)
    target = config["target"]["column"]
    validate_record_identifiers(frame, ["adult.data", "adult.test"])
    if frame[[target, "sex", "race"]].isna().any().any():
        raise ValueError("Target and sensitive attributes must be complete.")
    if set(frame[target].unique()) != {0, 1}:
        raise ValueError("Both binary target classes must be present.")

    keys = profile_keys(frame, predictors).tolist()
    unique_keys = sorted(set(keys))
    if len(unique_keys) < 3:
        raise ValueError("At least three distinct predictor groups are required.")
    key_index = {key: i for i, key in enumerate(unique_keys)}
    group_index = np.fromiter((key_index[key] for key in keys), dtype=np.int64,
                              count=len(keys))
    vectors, slices = _group_vectors(frame, group_index, len(unique_keys), target)
    capacities = target_sizes(len(frame))
    proportions = np.array([APPROVED_SPLIT_PROPORTIONS[p] for p in PARTITIONS])
    desired = proportions[:, None] * vectors.sum(axis=0)[None, :]
    # The size family uses the approved proportions in the objective; rounded
    # integer targets serve as the capacity constraint.
    scale = np.maximum(desired, 1.0)
    coefficients = np.empty_like(desired)
    for family, columns in slices.items():
        k = columns.stop - columns.start
        coefficients[:, columns] = OBJECTIVE_WEIGHTS[family] / (3 * k * scale[:, columns] ** 2)

    order = sorted(range(len(unique_keys)), key=lambda i: (
        -int(vectors[i, 0]), _group_digest(unique_keys[i], APPROVED_RANDOM_SEED), unique_keys[i]
    ))
    current = np.zeros_like(desired, dtype=np.int64)
    assigned = np.full(len(unique_keys), -1, dtype=np.int8)
    for position, i in enumerate(order):
        v = vectors[i]
        # Reserve one group per empty partition if only that many groups remain.
        empty = np.flatnonzero(current[:, 0] == 0)
        candidates = empty if len(order) - position == len(empty) else np.arange(3)
        fitting = candidates[current[candidates, 0] + v[0] <= capacities[candidates]]
        if fitting.size:
            candidates = fitting
        residual = current - desired
        # Exact change in the full objective; untouched partitions cancel.
        delta = np.sum(coefficients * (2 * residual * v + v * v), axis=1)
        chosen = min(candidates, key=lambda p: (float(delta[p]), int(p)))
        current[chosen] += v
        assigned[i] = chosen

    labels = pd.Series(np.array(PARTITIONS, dtype=object)[assigned[group_index]],
                       index=frame.index, name="partition")
    if (assigned < 0).any() or set(labels.unique()) != set(PARTITIONS):
        raise RuntimeError("Allocation failed to assign every group to nonempty partitions.")
    return labels


def split_dataset(frame: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Return three independent frames preserving all original columns and IDs."""
    labels = allocate_groups(frame, config).to_numpy()
    splits = {name: frame.iloc[np.flatnonzero(labels == name)].copy()
              for name in PARTITIONS}
    validate_partition_integrity(frame, splits, config)
    return splits


def validate_partition_integrity(original: pd.DataFrame,
                                 splits: Mapping[str, pd.DataFrame],
                                 config: Mapping[str, Any]) -> None:
    """Raise on missing, repeated, changed records or cross-partition profiles."""
    if set(splits) != set(PARTITIONS):
        raise ValueError("Unexpected partition names.")
    predictors = model_predictor_columns(config)
    original_by_id = original.set_index("record_id").sort_index()
    seen_ids: set[str] = set()
    seen_profiles: set[tuple[str, ...]] = set()
    for name in PARTITIONS:
        part = splits[name]
        if part.empty or list(part.columns) != list(original.columns):
            raise ValueError(f"Empty partition or schema mismatch: {name}.")
        validate_record_identifiers(part, ["adult.data", "adult.test"])
        ids = set(part["record_id"])
        profiles = set(profile_keys(part, predictors))
        if seen_ids & ids:
            raise ValueError(f"Record ID overlap: {name}.")
        if seen_profiles & profiles:
            raise ValueError(f"Predictor-profile overlap: {name}.")
        seen_ids.update(ids)
        seen_profiles.update(profiles)
    if seen_ids != set(original["record_id"]):
        raise ValueError("Partition record coverage differs from original dataset.")
    combined = pd.concat([splits[p] for p in PARTITIONS]).set_index("record_id").sort_index()
    pd.testing.assert_frame_equal(original_by_id, combined, check_exact=True)
