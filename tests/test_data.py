"""Focused unit tests for the S04.3 dataset loader (MIN-TASK-004).

Fixtures are small synthetic files written in the original UCI layout
(comma separated, one space after each comma, '?' for unknown) so the tests
exercise the real parsing and validation paths without touching the
downloaded dataset.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow plain `pytest` as well as `python -m pytest`
    sys.path.insert(0, str(REPO_ROOT))

from src import data_loader as dl  # noqa: E402

HEADER_LINE = "|1x3 Cross validator"


def make_row(**overrides: Any) -> list[str]:
    """Build one raw Adult record, overriding individual fields by name."""
    values: dict[str, Any] = {
        "age": 39,
        "workclass": "Private",
        "fnlwgt": 77516,
        "education": "Bachelors",
        "education-num": 13,
        "marital-status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital-gain": 2174,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States",
        "income": "<=50K",
    }
    values.update(overrides)
    return [str(values[column]) for column in dl.RAW_COLUMNS]


def write_raw(path: Path, rows: Iterable[Sequence[str]], header: str | None = None) -> Path:
    """Write records in the original 'value, value, ...' layout."""
    lines = [", ".join(row) for row in rows]
    if header is not None:
        lines.insert(0, header)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def config() -> dict[str, Any]:
    """The real approved configuration with record-count guards relaxed."""
    loaded = copy.deepcopy(dl.load_config(REPO_ROOT))
    for meta in loaded["dataset"]["files"].values():
        meta["expected_records"] = None
    return loaded


def write_fixture_manifest(root: Path, config: dict[str, Any]) -> Path:
    """Write the synthetic acquisition manifest the loader verifies before parsing.

    The real manifest is produced by ``acquire``; the fixture writes its own so
    integrity verification is exercised against the synthetic files and never
    against the downloaded dataset.
    """
    files: dict[str, Any] = {}
    for name, meta in config["dataset"]["files"].items():
        path = root / meta["raw_path"]
        files[name] = {
            "relative_path": meta["raw_path"],
            "role": meta["role"],
            "bytes": path.stat().st_size,
            "sha256": dl.sha256_of_file(path),
            "expected_records": meta.get("expected_records"),
            "observed_records": None,
            "has_header_line": bool(meta.get("has_header_line", False)),
        }
    payload = {
        "manifest_version": "1.0",
        "files": files,
        "record_counts": {"combined": None, "expected_combined": None},
    }
    path = root / config["paths"]["data_manifest"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.fixture()
def fixture_root(tmp_path: Path, config: dict[str, Any]) -> Path:
    """A miniature project root containing adult.data, adult.test and a manifest."""
    raw = tmp_path / "data" / "raw"
    train_rows = [
        make_row(),                                              # r1: label 0
        make_row(income=">50K"),                                 # r2: same predictors, conflicting label
        make_row(                                                # r3: exact missing markers
            age=52,
            workclass="?",
            occupation="?",
            education="HS-grad",
            relationship="Husband",
            **{"native-country": "?", "education-num": 9,
               "marital-status": "Married-civ-spouse", "hours-per-week": 60},
        ),
        make_row(),                                              # r4: exact full-record duplicate of r1
    ]
    test_rows = [
        # t1: predictors match r1, different fnlwgt; adult.test labels carry a period
        make_row(fnlwgt=99999, income="<=50K."),
        make_row(age=31, sex="Female", race="Black", income=">50K."),  # t2: trailing period
    ]
    write_raw(raw / "adult.data", train_rows)
    write_raw(raw / "adult.test", test_rows, header=HEADER_LINE)
    (raw / "adult.names").write_text("| synthetic fixture\n", encoding="utf-8")
    write_fixture_manifest(tmp_path, config)
    return tmp_path


def raw_frame(rows: Iterable[Sequence[str]]) -> pd.DataFrame:
    """Build a string-typed frame with the 15 approved raw columns."""
    return pd.DataFrame(list(rows), columns=list(dl.RAW_COLUMNS), dtype="string")


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #


def test_schema_accepts_the_approved_columns(config: dict[str, Any]) -> None:
    result = dl.validate_schema(raw_frame([make_row()]), config)
    assert result["passed"] is True
    assert result["expected_columns"] == list(dl.RAW_COLUMNS)


def test_schema_rejects_a_missing_column(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row()]).drop(columns=["sex"])
    with pytest.raises(dl.SchemaError, match="missing required columns"):
        dl.validate_schema(frame, config)


def test_schema_rejects_an_unexpected_column(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row()]).assign(leak="x")
    with pytest.raises(dl.SchemaError, match="unexpected columns"):
        dl.validate_schema(frame, config)


def test_schema_rejects_reordered_columns(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row()])
    order = list(dl.RAW_COLUMNS)
    order[0], order[1] = order[1], order[0]
    with pytest.raises(dl.SchemaError, match="does not match the approved order"):
        dl.validate_schema(frame[order], config)


# --------------------------------------------------------------------------- #
# Raw parsing: introductory line, whitespace and missing markers
# --------------------------------------------------------------------------- #


def test_test_file_introductory_line_is_skipped(fixture_root: Path, config: dict[str, Any]) -> None:
    path = fixture_root / "data" / "raw" / "adult.test"
    assert dl.first_line(path) == HEADER_LINE
    frame = dl.read_raw_file(path, has_header_line=True, config=config)
    assert len(frame) == 2
    assert set(frame["income"].tolist()) == {"<=50K.", ">50K."}


def test_introductory_line_mismatch_is_rejected(tmp_path: Path, config: dict[str, Any]) -> None:
    path = write_raw(tmp_path / "adult.test", [make_row()], header="|unexpected banner")
    with pytest.raises(dl.SchemaError, match="unexpected introductory line"):
        dl.read_raw_file(path, has_header_line=True, config=config)


def test_missing_markers_become_missing_values(fixture_root: Path, config: dict[str, Any]) -> None:
    path = fixture_root / "data" / "raw" / "adult.data"
    frame = dl.read_raw_file(path, has_header_line=False, config=config)
    assert int(frame["workclass"].isna().sum()) == 1
    assert int(frame["occupation"].isna().sum()) == 1
    assert int(frame["native-country"].isna().sum()) == 1
    assert int(frame["education"].isna().sum()) == 0
    assert frame.loc[0, "workclass"] == "Private"


def test_only_exact_markers_are_replaced(tmp_path: Path, config: dict[str, Any]) -> None:
    path = write_raw(tmp_path / "adult.data", [make_row(workclass="?x"), make_row(workclass="?")])
    frame = dl.read_raw_file(path, has_header_line=False, config=config)
    assert frame.loc[0, "workclass"] == "?x"
    assert frame.loc[0, "workclass"] is not pd.NA
    assert frame.loc[1, "workclass"] is pd.NA


def test_whitespace_is_stripped(tmp_path: Path, config: dict[str, Any]) -> None:
    path = tmp_path / "adult.data"
    path.write_text(" 39 , Private ,  77516, Bachelors, 13, Never-married, Adm-clerical, "
                    "Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n",
                    encoding="utf-8")
    frame = dl.read_raw_file(path, has_header_line=False, config=config)
    assert frame.loc[0, "age"] == "39"
    assert frame.loc[0, "workclass"] == "Private"
    assert frame.loc[0, "income"] == "<=50K"


# --------------------------------------------------------------------------- #
# Malformed row width and record-identifier alignment
# --------------------------------------------------------------------------- #


def test_short_row_is_rejected_with_its_physical_line(tmp_path: Path, config: dict[str, Any]) -> None:
    rows = [make_row(), make_row()[:-1], make_row()]
    path = write_raw(tmp_path / "adult.data", rows)
    with pytest.raises(dl.SchemaError, match="do not contain exactly 15 fields"):
        dl.read_raw_file(path, has_header_line=False, config=config)


def test_long_row_is_rejected(tmp_path: Path, config: dict[str, Any]) -> None:
    rows = [make_row(), [*make_row(), "extra"]]
    path = write_raw(tmp_path / "adult.data", rows)
    with pytest.raises(dl.SchemaError, match="do not contain exactly 15 fields"):
        dl.read_raw_file(path, has_header_line=False, config=config)


def test_malformed_row_in_test_file_skips_the_introductory_line(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    path = write_raw(tmp_path / "adult.test", [make_row(), make_row()[:-2]], header=HEADER_LINE)
    with pytest.raises(dl.SchemaError) as excinfo:
        dl.read_raw_file(path, has_header_line=True, config=config)
    assert "'line_number': 3" in str(excinfo.value)


def test_row_width_counts_blanks_as_absent(tmp_path: Path, config: dict[str, Any]) -> None:
    path = tmp_path / "adult.data"
    path.write_text(", ".join(make_row()) + "\n\n" + ", ".join(make_row()) + "\n", encoding="utf-8")
    result = dl.verify_row_widths(path, expected_fields=15, has_header_line=False)
    assert result["data_rows"] == 2
    assert result["malformed_rows"] == 0


def test_record_identifiers_are_stable_unique_and_positional(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row(), make_row(age=52), make_row(age=31)])
    first = dl.assign_record_identifiers(frame, "adult.data")
    second = dl.assign_record_identifiers(frame.copy(), "adult.data")
    assert first["record_id"].tolist() == [
        "adult.data:000000",
        "adult.data:000001",
        "adult.data:000002",
    ]
    assert first["record_id"].tolist() == second["record_id"].tolist()
    assert first["record_id"].is_unique
    assert first["source_row_number"].tolist() == [0, 1, 2]
    assert dl.validate_record_identifiers(first)["unique_identifiers"] is True


def test_identifiers_stay_aligned_after_parsing_both_files(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    frame, info = dl.prepare_dataset(config, fixture_root)
    counts = frame["source_file"].value_counts().to_dict()
    assert counts == {"adult.data": 4, "adult.test": 2}
    audit = frame[["record_id", "source_file", "source_row_number", "age"]].head(5)
    assert audit["record_id"].tolist() == [
        "adult.data:000000",
        "adult.data:000001",
        "adult.data:000002",
        "adult.data:000003",
        "adult.test:000000",
    ]
    assert audit["age"].tolist() == [39, 39, 52, 39, 39]
    assert info["identifiers"]["sources"] == {"adult.data": 4, "adult.test": 2}


def test_duplicate_record_id_is_rejected(config: dict[str, Any]) -> None:
    frame = dl.assign_record_identifiers(raw_frame([make_row(), make_row()]), "adult.data")
    frame.loc[1, "record_id"] = frame.loc[0, "record_id"]
    with pytest.raises(dl.SchemaError, match="record_id is not unique"):
        dl.validate_record_identifiers(frame)


# --------------------------------------------------------------------------- #
# Target encoding
# --------------------------------------------------------------------------- #


def target_frame(labels: Sequence[Any]) -> pd.DataFrame:
    """A minimal frame carrying only the target column as strings."""
    return pd.DataFrame({"income": pd.array(list(labels), dtype="string")})


def test_target_is_encoded_exactly_as_approved(config: dict[str, Any]) -> None:
    frame, info = dl.encode_target(target_frame(["<=50K", ">50K", ">50K", "<=50K"]), config)
    assert frame["income"].tolist() == [0, 1, 1, 0]
    assert str(frame["income"].dtype) == "int8"
    assert info["encoded_counts"] == {"1": 2, "0": 2}
    assert info["mapping"] == {">50K": 1, "<=50K": 0}


def test_trailing_period_labels_are_normalised(config: dict[str, Any]) -> None:
    frame, info = dl.encode_target(target_frame([">50K.", "<=50K."]), config)
    assert frame["income"].tolist() == [1, 0]
    assert info["normalised_label_counts"] == {">50K": 1, "<=50K": 1}
    assert info["raw_label_counts"] == {">50K.": 1, "<=50K.": 1}


def test_unexpected_target_label_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(dl.TargetLabelError, match="Unrecognised target label"):
        dl.encode_target(target_frame(["<=50K", "50K"]), config)


def test_target_label_with_missing_marker_is_rejected(config: dict[str, Any]) -> None:
    frame = target_frame(["<=50K", pd.NA])
    with pytest.raises(dl.TargetLabelError, match="missing value"):
        dl.encode_target(frame, config)


# --------------------------------------------------------------------------- #
# Numerical validation
# --------------------------------------------------------------------------- #


def test_numerical_columns_become_integers(config: dict[str, Any]) -> None:
    converted = dl.convert_numerical_columns(raw_frame([make_row()]), config)
    for column in config["schema"]["numerical_columns"]:
        assert pd.api.types.is_integer_dtype(converted[column]), column
    assert dl.validate_numerical_fields(converted, config)["age"]["min"] == 39


def test_non_numeric_value_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(dl.NumericFieldError, match="non-numeric values"):
        dl.convert_numerical_columns(raw_frame([make_row(age="thirty")]), config)


def test_missing_numerical_value_is_rejected(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row()])
    frame.loc[0, "age"] = pd.NA
    with pytest.raises(dl.NumericFieldError, match="missing value"):
        dl.convert_numerical_columns(frame, config)


def test_fractional_numerical_value_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(dl.NumericFieldError, match="non-integral"):
        dl.convert_numerical_columns(raw_frame([make_row(age="39.5")]), config)


def test_out_of_range_numerical_value_is_rejected(config: dict[str, Any]) -> None:
    converted = dl.convert_numerical_columns(raw_frame([make_row()]), config)
    converted.loc[0, "hours-per-week"] = 999
    with pytest.raises(dl.NumericFieldError, match="outside \\[1, 168\\]"):
        dl.validate_numerical_fields(converted, config)


# --------------------------------------------------------------------------- #
# Sensitive attributes
# --------------------------------------------------------------------------- #


def sensitive_frame(**overrides: Any) -> pd.DataFrame:
    values = {"sex": "Male", "race": "White"}
    values.update(overrides)
    return pd.DataFrame({key: pd.array([value], dtype="string") for key, value in values.items()})


def test_complete_sensitive_attributes_pass(config: dict[str, Any]) -> None:
    info = dl.validate_sensitive_attributes(sensitive_frame(), config)
    assert info["sex"]["missing"] == 0
    assert info["race"]["counts"] == {"White": 1}


def test_missing_sensitive_value_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(dl.SensitiveAttributeError, match="missing value"):
        dl.validate_sensitive_attributes(sensitive_frame(sex=pd.NA), config)


def test_unknown_sensitive_category_is_rejected(config: dict[str, Any]) -> None:
    with pytest.raises(dl.SensitiveAttributeError, match="unknown categories"):
        dl.validate_sensitive_attributes(sensitive_frame(race="Martian"), config)


def test_absent_sensitive_column_is_rejected(config: dict[str, Any]) -> None:
    frame = pd.DataFrame({"sex": pd.array(["Male"], dtype="string")})
    with pytest.raises(dl.SensitiveAttributeError, match="is absent"):
        dl.validate_sensitive_attributes(frame, config)


# --------------------------------------------------------------------------- #
# Predictor policy
# --------------------------------------------------------------------------- #


def test_predictor_selection_is_exactly_the_ten_approved_columns(config: dict[str, Any]) -> None:
    predictors = dl.model_predictor_columns(config)
    assert predictors == [
        "age",
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
    ]
    assert len(predictors) == 10
    for excluded in ("sex", "race", "fnlwgt", "education-num"):
        assert excluded not in predictors
    assert "income" not in predictors


def test_excluded_and_sensitive_columns_remain_in_the_cleaned_frame(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    frame, _ = dl.prepare_dataset(config, fixture_root)
    for column in ("sex", "race", "fnlwgt", "education-num"):
        assert column in frame.columns
    assert config["excluded_predictors"] == ["sex", "race", "fnlwgt", "education-num"]
    assert config["sensitive_attributes"]["primary"] == "sex"
    assert config["sensitive_attributes"]["secondary"] == "race"


# --------------------------------------------------------------------------- #
# Duplicates, conflicting labels and source overlap
# --------------------------------------------------------------------------- #


def duplicate_fixture(fixture_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Prepare the synthetic dataset and return its duplicate investigation."""
    frame, info = dl.prepare_dataset(config, fixture_root)
    return {"frame": frame, "info": info, "duplicates": dl.investigate_duplicates(frame, config)}


def test_full_record_duplicates_are_counted(fixture_root: Path, config: dict[str, Any]) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["full_record_duplicates"]
    # r1 and r4 are identical across all 15 raw columns; r2 differs by label,
    # t1 differs by fnlwgt, so exactly one group of two remains.
    assert report["records"] == 6
    assert report["distinct_profile_groups"] == 5
    assert report["duplicate_row_count"] == 1
    assert report["repeated_group_count"] == 1
    assert report["excess_rows_beyond_first"] == 1
    assert report["max_group_size"] == 2
    assert report["group_size_distribution"] == {"1": 4, "2": 1}


def test_predictor_profile_duplicates_are_counted(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["predictor_profile_duplicates"]
    # r1, r2, r4 and t1 all share the ten predictors; only r3 and t2 are unique.
    assert report["distinct_profile_groups"] == 3
    assert report["duplicate_row_count"] == 3
    assert report["repeated_group_count"] == 1
    assert report["records_in_repeated_groups"] == 4
    assert report["max_group_size"] == 4
    assert report["column_count"] == 10
    assert report["columns"] == dl.model_predictor_columns(config)


def test_profile_duplicates_ignore_the_excluded_columns(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    """t1 differs from r1 only in fnlwgt, which is not a model predictor."""
    result = duplicate_fixture(fixture_root, config)
    assert result["duplicates"]["full_record_duplicates"]["duplicate_row_count"] == 1
    assert result["duplicates"]["predictor_profile_duplicates"]["duplicate_row_count"] == 3


def test_missing_values_are_treated_as_equal_in_profiles(config: dict[str, Any]) -> None:
    frame = pd.DataFrame(
        {
            "age": pd.array([30, 30], dtype="Int64"),
            "workclass": pd.array([pd.NA, pd.NA], dtype="string"),
        }
    )
    keys = dl.profile_keys(frame, ["age", "workclass"])
    assert keys.nunique() == 1
    assert keys.iloc[0] == ("30", dl.MISSING_SENTINEL)


def test_conflicting_label_groups_are_reported(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["conflicting_labels"]
    assert report["conflicting_group_count"] == 1
    assert report["records_in_conflicting_groups"] == 4
    assert report["records_in_conflicting_groups_by_source"] == {
        "adult.data": 3,
        "adult.test": 1,
    }
    assert report["max_conflicting_group_size"] == 4
    assert report["target"] == "income"
    assert report["samples"][0]["profile"]["age"] == "39"
    assert report["samples"][0]["target_counts"] == {"0": 3, "1": 1}
    assert report["samples"][0]["source_files"] == ["adult.data", "adult.test"]


def test_conflicting_labels_are_not_described_as_errors(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["conflicting_labels"]
    text = json.dumps(report).lower()
    assert "not evidence of corrupted or erroneous labels" in text
    assert "distinct individuals can share every recorded predictor" in text
    for forbidden in ("irreducible label noise", "defective", "corrupt records"):
        assert forbidden not in text


def test_source_file_predictor_profile_overlap_is_reported(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["source_overlap_predictor_profile"]
    assert report["profiles_present_in_both_files"] == 1
    assert report["records_in_shared_profiles"] == 4
    assert report["records_in_shared_profiles_by_source"] == {
        "adult.data": 3,
        "adult.test": 1,
    }
    assert report["max_shared_group_size"] == 4


def test_source_file_full_record_overlap_is_reported(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]["source_overlap_full_record"]
    # t1 carries a different fnlwgt, so no full record is shared across files.
    assert report["profiles_present_in_both_files"] == 0
    assert report["records_in_shared_profiles"] == 0


def test_overlap_is_described_as_a_potential_leakage_risk(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    report = duplicate_fixture(fixture_root, config)["duplicates"]
    text = report["source_overlap_predictor_profile"]["interpretation"].lower()
    assert "potential leakage risk" in text
    assert "not proof of duplicated people" in text
    assert "already leak records" not in text


def test_all_observations_are_preserved(fixture_root: Path, config: dict[str, Any]) -> None:
    result = duplicate_fixture(fixture_root, config)
    info = result["info"]
    assert info["raw_records"] == 6
    assert info["cleaned_records"] == 6
    assert len(result["frame"]) == 6
    assert result["frame"]["record_id"].is_unique
    assert result["duplicates"]["action_taken"].startswith("None.")


# --------------------------------------------------------------------------- #
# Configuration validation
# --------------------------------------------------------------------------- #


def config_with(tmp_path: Path, mutate: Any) -> dict[str, Any]:
    """Load a copy of the real configuration, mutate it and validate it again."""
    config = copy.deepcopy(dl.load_config(REPO_ROOT))
    mutate(config)
    path = tmp_path / "configs" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config), encoding="utf-8")
    return dl.load_config(tmp_path)


def test_real_configuration_is_valid_and_uses_seed_42() -> None:
    config = dl.load_config(REPO_ROOT)
    assert config["random_seed"] == 42
    assert dl.model_predictor_columns(config) == list(dl.APPROVED_PREDICTORS)
    seeds = dl._configured_seeds(config)
    assert seeds == {"random_seed": 42}


def test_a_second_differing_seed_is_rejected(tmp_path: Path) -> None:
    """A correct random_seed must not excuse a contradicting split seed."""

    def mutate(config: dict[str, Any]) -> None:
        config["split"]["seed"] = 7

    with pytest.raises(dl.ConfigurationError, match="every configured seed must be 42"):
        config_with(tmp_path, mutate)


def test_a_mismatched_top_level_seed_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["random_seed"] = 7

    with pytest.raises(dl.ConfigurationError, match="every configured seed must be 42"):
        config_with(tmp_path, mutate)


def test_a_differing_seed_inside_a_list_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["seeds"] = [42, 7]

    with pytest.raises(dl.ConfigurationError, match="every configured seed must be 42"):
        config_with(tmp_path, mutate)


def test_a_consistent_extra_seed_is_accepted(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["seed"] = 42
        config["split"]["model_seed"] = 42

    config = config_with(tmp_path, mutate)
    assert dl._configured_seeds(config) == {
        "random_seed": 42,
        "split.seed": 42,
        "split.model_seed": 42,
    }


def test_inverted_target_encoding_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["target"]["mapping"] = {">50K": 0, "<=50K": 1}

    with pytest.raises(dl.ConfigurationError, match="target encoding must be"):
        config_with(tmp_path, mutate)


def test_extra_target_label_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["target"]["mapping"]["50K"] = 2

    with pytest.raises(dl.ConfigurationError, match="target.mapping must use exactly"):
        config_with(tmp_path, mutate)


def test_swapped_positive_label_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["target"]["positive_label"] = "<=50K"

    with pytest.raises(dl.ConfigurationError, match="positive_label must be '>50K'"):
        config_with(tmp_path, mutate)


def test_incomplete_exclusion_list_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["excluded_predictors"] = ["sex", "race", "fnlwgt"]

    with pytest.raises(dl.ConfigurationError, match="excluded_predictors must be exactly"):
        config_with(tmp_path, mutate)


def test_unexpected_exclusion_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["excluded_predictors"] = ["sex", "race", "fnlwgt", "education-num", "age"]

    with pytest.raises(dl.ConfigurationError, match="excluded_predictors must be exactly"):
        config_with(tmp_path, mutate)


def test_changed_primary_sensitive_attribute_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["sensitive_attributes"]["primary"] = "race"
        config["sensitive_attributes"]["secondary"] = "sex"

    with pytest.raises(dl.ConfigurationError, match="primary sensitive attribute must be"):
        config_with(tmp_path, mutate)


def test_extra_sensitive_attribute_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["sensitive_attributes"]["domains"]["age"] = ["39"]

    with pytest.raises(dl.ConfigurationError, match="sensitive attributes must be exactly"):
        config_with(tmp_path, mutate)


# --------------------------------------------------------------------------- #
# Acquisition safety: existing raw files are never silently replaced
# --------------------------------------------------------------------------- #

def build_archive(tmp_path: Path, content: str) -> Path:
    archive = tmp_path / "adult.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("adult.data", content)
    return archive


def test_differing_existing_raw_file_aborts_without_approval(tmp_path: Path) -> None:
    archive = build_archive(tmp_path, "new, content\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    target = raw / "adult.data"
    target.write_text("existing, protected, content\n", encoding="utf-8")
    before = hashlib.sha256(target.read_bytes()).hexdigest()

    with pytest.raises(dl.AcquisitionError, match="Refusing to modify"):
        dl.extract_required_members(archive, raw, ["adult.data"])

    assert hashlib.sha256(target.read_bytes()).hexdigest() == before
    assert target.read_text(encoding="utf-8") == "existing, protected, content\n"


def test_identical_existing_raw_file_is_reused(tmp_path: Path) -> None:
    archive = build_archive(tmp_path, "same, content\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "adult.data").write_bytes(b"same, content\n")

    extracted = dl.extract_required_members(archive, raw, ["adult.data"])
    assert extracted["adult.data"]["action"] == "reused_existing_identical_file"
    assert extracted["adult.data"]["sha256"] == extracted["adult.data"]["archive_member_sha256"]


def test_replacement_requires_explicit_approval(tmp_path: Path) -> None:
    archive = build_archive(tmp_path, "new, content\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "adult.data").write_text("old, content\n", encoding="utf-8")

    extracted = dl.extract_required_members(
        archive, raw, ["adult.data"], allow_replace=True
    )
    assert extracted["adult.data"]["action"] == "overwritten_with_explicit_approval"
    assert (raw / "adult.data").read_text(encoding="utf-8") == "new, content\n"


# --------------------------------------------------------------------------- #
# QA-01: the approved split configuration
# --------------------------------------------------------------------------- #

def test_approved_split_configuration_is_accepted() -> None:
    config = dl.load_config(REPO_ROOT)
    proportions = config["split"]["proportions"]
    assert proportions == dl.APPROVED_SPLIT_PROPORTIONS
    assert set(proportions) == {"train", "validation", "protected_test"}
    assert proportions["train"] == 0.64
    assert proportions["validation"] == 0.16
    assert proportions["protected_test"] == 0.20


def test_wrong_split_proportion_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"]["train"] = 0.70

    with pytest.raises(dl.ConfigurationError, match="split proportion 'train' must be 0.64"):
        config_with(tmp_path, mutate)


def test_missing_partition_name_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"].pop("validation")

    with pytest.raises(dl.ConfigurationError, match="missing \\['validation'\\]"):
        config_with(tmp_path, mutate)


def test_unexpected_partition_name_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"]["holdout"] = 0.0

    with pytest.raises(dl.ConfigurationError, match="unexpected \\['holdout'\\]"):
        config_with(tmp_path, mutate)


def test_non_numeric_split_proportion_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"]["validation"] = "0.16"

    with pytest.raises(dl.ConfigurationError, match="must be a number"):
        config_with(tmp_path, mutate)


def test_boolean_split_proportion_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"]["validation"] = True

    with pytest.raises(dl.ConfigurationError, match="must be a number"):
        config_with(tmp_path, mutate)


def test_out_of_range_split_proportion_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["proportions"]["protected_test"] = -0.2

    with pytest.raises(dl.ConfigurationError, match="strictly between 0 and 1"):
        config_with(tmp_path, mutate)


# --------------------------------------------------------------------------- #
# QA-02: seeds must be the approved integer
# --------------------------------------------------------------------------- #

def test_fractional_seed_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["random_seed"] = 42.5

    with pytest.raises(dl.ConfigurationError, match="fractional, boolean and string values"):
        config_with(tmp_path, mutate)


def test_boolean_seed_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["split"]["seed"] = True

    with pytest.raises(dl.ConfigurationError, match="rejected rather than converted"):
        config_with(tmp_path, mutate)


def test_string_seed_is_rejected(tmp_path: Path) -> None:
    def mutate(config: dict[str, Any]) -> None:
        config["random_seed"] = "42"

    with pytest.raises(dl.ConfigurationError, match="rejected rather than converted"):
        config_with(tmp_path, mutate)


# --------------------------------------------------------------------------- #
# QA-03: record identifiers are positional, not index-aligned
# --------------------------------------------------------------------------- #

def test_source_row_numbers_ignore_a_non_default_index(config: dict[str, Any]) -> None:
    frame = raw_frame([make_row(), make_row(age=52), make_row(age=31), make_row(age=44)])
    shuffled = frame.iloc[[2, 0, 3, 1]]
    assert shuffled.index.tolist() == [2, 0, 3, 1]

    identified = dl.assign_record_identifiers(shuffled, "adult.data")
    assert identified["source_row_number"].tolist() == [0, 1, 2, 3]
    assert identified["source_row_number"].isna().sum() == 0
    assert identified["record_id"].tolist() == [
        "adult.data:000000",
        "adult.data:000001",
        "adult.data:000002",
        "adult.data:000003",
    ]
    assert identified["age"].tolist() == ["31", "39", "44", "52"]
    assert dl.validate_record_identifiers(identified)["identifier_provenance_mismatches"] == 0


# --------------------------------------------------------------------------- #
# QA-04: provenance validation
# --------------------------------------------------------------------------- #

def valid_identified_frame(config: dict[str, Any]) -> pd.DataFrame:
    return dl.assign_record_identifiers(raw_frame([make_row(), make_row(age=52)]), "adult.data")


def test_missing_source_metadata_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame.loc[0, "source_file"] = pd.NA
    with pytest.raises(dl.SchemaError, match="source_file contains 1 missing"):
        dl.validate_record_identifiers(frame)


def test_missing_source_row_number_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config).astype({"source_row_number": "Int64"})
    frame.loc[1, "source_row_number"] = pd.NA
    with pytest.raises(dl.SchemaError, match="source_row_number contains 1 missing"):
        dl.validate_record_identifiers(frame)


def test_unknown_source_file_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame.loc[0, "record_id"] = "adult.extra:000000"
    frame.loc[0, "source_file"] = "adult.extra"
    with pytest.raises(dl.SchemaError, match="were not acquired"):
        dl.validate_record_identifiers(frame, ["adult.data", "adult.test"])


def test_negative_source_row_number_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame.loc[1, "source_row_number"] = -1
    frame.loc[1, "record_id"] = "adult.data:-00001"
    with pytest.raises(dl.SchemaError, match="negative value"):
        dl.validate_record_identifiers(frame, ["adult.data"])


def test_fractional_source_row_number_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame["source_row_number"] = frame["source_row_number"].astype("float64")
    with pytest.raises(dl.SchemaError, match="must be an integer column"):
        dl.validate_record_identifiers(frame)


def test_record_id_disagreeing_with_provenance_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame.loc[1, "record_id"] = "adult.data:000007"
    with pytest.raises(dl.SchemaError, match="do not agree with their source metadata"):
        dl.validate_record_identifiers(frame)


def test_record_id_naming_the_wrong_source_file_is_rejected(config: dict[str, Any]) -> None:
    frame = valid_identified_frame(config)
    frame.loc[1, "record_id"] = "adult.test:000001"
    with pytest.raises(dl.SchemaError, match="do not agree with their source metadata"):
        dl.validate_record_identifiers(frame)


def test_valid_provenance_passes_and_is_reported(config: dict[str, Any]) -> None:
    frame = dl.assign_record_identifiers(
        raw_frame([make_row(), make_row(age=52), make_row(age=31)]), "adult.test"
    )
    info = dl.validate_record_identifiers(frame, ["adult.data", "adult.test"])
    assert info["identifier_count"] == 3
    assert info["unique_identifiers"] is True
    assert info["allowed_sources"] == ["adult.data", "adult.test"]
    assert info["missing_metadata"] == 0
    assert info["negative_row_numbers"] == 0
    assert info["identifier_provenance_mismatches"] == 0
    assert info["duplicate_source_row_pairs"] == 0
    assert info["sources"] == {"adult.test": 3}


# --------------------------------------------------------------------------- #
# QA-05: categorical domains
# --------------------------------------------------------------------------- #

def categorical_frame(**overrides: Any) -> pd.DataFrame:
    """One row holding a valid value for each categorical predictor."""
    values: dict[str, Any] = {
        "workclass": "Private",
        "education": "Bachelors",
        "marital-status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Not-in-family",
        "native-country": "United-States",
    }
    values.update(overrides)
    return pd.DataFrame({key: pd.array([value], dtype="string") for key, value in values.items()})


def test_unexpected_categorical_value_is_rejected(config: dict[str, Any]) -> None:
    frame = categorical_frame(workclass="Gig-economy")
    with pytest.raises(dl.CategoricalDomainError, match="outside its configured domain"):
        dl.validate_categorical_domains(frame, config)


def test_empty_categorical_value_is_rejected(config: dict[str, Any]) -> None:
    frame = categorical_frame(workclass="")
    with pytest.raises(dl.CategoricalDomainError, match="empty "):
        dl.validate_categorical_domains(frame, config)


def test_missing_categorical_values_are_preserved(config: dict[str, Any]) -> None:
    frame = categorical_frame(workclass=pd.NA)
    info = dl.validate_categorical_domains(frame, config)
    assert info["workclass"]["missing"] == 1
    assert info["workclass"]["unexpected_categories"] == 0
    assert frame["workclass"].isna().tolist() == [True]


def test_only_predictors_are_domain_checked(config: dict[str, Any]) -> None:
    """The target and the sensitive attributes keep their own validation."""
    info = dl.validate_categorical_domains(categorical_frame(), config)
    assert "income" not in info
    assert "sex" not in info
    assert "race" not in info
    assert set(info) == {
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "native-country",
    }


def test_real_dataset_categorical_domains_validate(fixture_root: Path, config: dict[str, Any]) -> None:
    frame, info = dl.prepare_dataset(config, fixture_root)
    assert info["categorical"]["workclass"]["missing"] == 1
    assert "Gig-economy" not in info["categorical"]["workclass"]["counts"]


# --------------------------------------------------------------------------- #
# QA-06: raw integrity against the acquisition manifest
# --------------------------------------------------------------------------- #

def test_matching_manifest_verifies_every_raw_file(fixture_root: Path, config: dict[str, Any]) -> None:
    result = dl.verify_raw_integrity(fixture_root, config)
    assert result["verified"] is True
    assert set(result["files"]) == {"adult.data", "adult.test", "adult.names"}
    for name, meta in result["files"].items():
        assert meta["matches_manifest"] is True
        assert meta["sha256"] == dl.sha256_of_file(fixture_root / "data" / "raw" / name)


def test_checksum_mismatch_aborts_loading(fixture_root: Path, config: dict[str, Any]) -> None:
    manifest_path = fixture_root / config["paths"]["data_manifest"]
    manifest_before = manifest_path.read_bytes()
    raw = fixture_root / "data" / "raw" / "adult.data"
    raw.write_bytes(raw.read_bytes().replace(b"Private", b"Privates", 1))

    with pytest.raises(dl.RawIntegrityError, match="checksum mismatch for 'adult.data'"):
        dl.prepare_dataset(config, fixture_root)

    # The acquisition manifest is never rewritten to make modified files pass.
    assert manifest_path.read_bytes() == manifest_before


def test_missing_manifest_is_rejected(fixture_root: Path, config: dict[str, Any]) -> None:
    (fixture_root / config["paths"]["data_manifest"]).unlink()
    with pytest.raises(dl.RawIntegrityError, match="manifest not found"):
        dl.prepare_dataset(config, fixture_root)


def test_manifest_without_a_fingerprint_is_rejected(
    fixture_root: Path, config: dict[str, Any]
) -> None:
    path = fixture_root / config["paths"]["data_manifest"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["files"]["adult.data"].pop("sha256")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(dl.RawIntegrityError, match="records no sha256 fingerprint"):
        dl.verify_raw_integrity(fixture_root, config)


def test_unsafe_archive_member_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("sub/adult.data", "x\n")
    with pytest.raises(dl.AcquisitionError, match="unsafe archive member"):
        dl.extract_required_members(archive, tmp_path / "raw", ["sub/adult.data"])