"""Dataset acquisition, loading and integrity validation for UCI Adult Income.

Scope: S04.3 only (MIN-TASK-004). This module acquires the official archive,
loads the two raw data files, validates schema and field-level integrity,
assigns stable record identifiers and reports duplicate / conflicting-label
statistics. It deliberately does NOT partition, clean duplicates, fit
preprocessing or train models.

Run from the repository root:

    python -m src.data_loader acquire    # download + extract + write manifest
    python -m src.data_loader report     # validate + write quality report
    python -m src.data_loader validate    # validate and print a summary only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

RAW_COLUMNS: tuple[str, ...] = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
)

RECORD_ID_COLUMN = "record_id"
SOURCE_FILE_COLUMN = "source_file"
SOURCE_ROW_COLUMN = "source_row_number"
METADATA_COLUMNS: tuple[str, ...] = (
    RECORD_ID_COLUMN,
    SOURCE_FILE_COLUMN,
    SOURCE_ROW_COLUMN,
)

DEFAULT_CONFIG_PATH = Path("configs") / "config.json"
USER_AGENT = "SmartED-bias-analysis/1.0 (dataset acquisition, S04.3)"

# Approved assignments (mirrors configs/config.json). Validation compares the
# configuration against these values so a drifted configuration fails loudly
# instead of silently changing the experiment.
APPROVED_RANDOM_SEED = 42
APPROVED_TARGET_MAPPING: dict[str, int] = {">50K": 1, "<=50K": 0}
APPROVED_EXCLUDED_PREDICTORS: frozenset[str] = frozenset(
    {"sex", "race", "fnlwgt", "education-num"}
)
APPROVED_SENSITIVE_ATTRIBUTES: frozenset[str] = frozenset({"sex", "race"})
APPROVED_PRIMARY_SENSITIVE = "sex"
APPROVED_SECONDARY_SENSITIVE = "race"
APPROVED_PREDICTORS: tuple[str, ...] = (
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
)
APPROVED_PREDICTOR_COUNT = len(APPROVED_PREDICTORS)
APPROVED_SPLIT_PROPORTIONS: dict[str, float] = {
    "train": 0.64,
    "validation": 0.16,
    "protected_test": 0.20,
}
SEED_KEY_NAMES = ("seed", "random_seed", "seeds", "random_seeds")


# --------------------------------------------------------------------------- #
# Explicit validation errors
# --------------------------------------------------------------------------- #


class DataValidationError(ValueError):
    """Base class for every dataset integrity failure."""


class ConfigurationError(DataValidationError):
    """The JSON configuration is missing or internally inconsistent."""


class AcquisitionError(RuntimeError):
    """The archive could not be downloaded, inspected or extracted."""


class RecordCountError(DataValidationError):
    """A raw file does not contain the expected number of observations."""


class SchemaError(DataValidationError):
    """The parsed table does not match the approved column schema."""


class NumericFieldError(DataValidationError):
    """A numerical field contains unparseable, missing or out-of-range values."""


class TargetLabelError(DataValidationError):
    """The target column contains labels outside the approved mapping."""


class SensitiveAttributeError(DataValidationError):
    """A sensitive attribute is missing or contains unknown categories."""


class CategoricalDomainError(DataValidationError):
    """A categorical predictor contains a value outside its configured domain."""


class RawIntegrityError(DataValidationError):
    """A raw dataset file no longer matches its recorded acquisition fingerprint."""


# --------------------------------------------------------------------------- #
# Paths and configuration
# --------------------------------------------------------------------------- #


def repo_root_default() -> Path:
    """Return the repository root inferred from this module's location."""
    return Path(__file__).resolve().parents[1]


def resolve_root(root: Path | str | None = None) -> Path:
    """Resolve the repository root, defaulting to the module's parent project."""
    if root is None:
        return repo_root_default()
    return Path(root).expanduser().resolve()


def load_config(root: Path | str | None = None, config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and sanity-check the approved JSON configuration."""
    resolved_root = resolve_root(root)
    path = Path(config_path) if config_path is not None else resolved_root / DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    _check_config(config, path)
    return config


def _is_seed_key(key: Any) -> bool:
    """Return True for configuration keys that declare a random seed."""
    lowered = str(key).lower()
    return lowered in SEED_KEY_NAMES or lowered.endswith("_seed") \
        or lowered.endswith("_seeds")


def _configured_seeds(config: Mapping[str, Any]) -> dict[str, Any]:
    """Collect every seed-like setting as ``{"dotted.path": raw_value}``.

    Values are returned exactly as configured, with no coercion, so validation
    can reject fractional, boolean and string seeds instead of quietly turning
    them into integers. Every collected seed must equal
    :data:`APPROVED_RANDOM_SEED`; checking a single hard-coded location would
    let a second, contradicting seed slip by.
    """
    found: dict[str, Any] = {}

    def visit(node: Any, prefix: str) -> None:
        if not isinstance(node, Mapping):
            return
        for key, value in node.items():
            name = f"{prefix}{key}"
            if _is_seed_key(key):
                if isinstance(value, (list, tuple)):
                    for index, item in enumerate(value):
                        found[f"{name}[{index}]"] = item
                elif isinstance(value, Mapping):
                    for inner, item in value.items():
                        found[f"{name}.{inner}"] = item
                else:
                    found[name] = value
            elif isinstance(value, Mapping):
                visit(value, f"{name}.")

    visit(config, "")
    return found


def _check_config(config: Mapping[str, Any], path: Path) -> None:
    """Verify that the configuration contains the keys this module relies on."""
    required_top = ("dataset", "parsing", "schema", "target", "sensitive_attributes",
                    "excluded_predictors", "split", "paths")
    missing = [key for key in required_top if key not in config]
    if missing:
        raise ConfigurationError(f"{path} is missing required sections: {missing}")

    columns = list(config["schema"]["columns"])
    if tuple(columns) != RAW_COLUMNS:
        raise ConfigurationError(
            f"{path}: schema.columns does not match the approved 15-column order."
        )

    target = config["target"]["column"]
    if target not in columns:
        raise ConfigurationError(f"{path}: target column {target!r} not in schema.")
    observed_mapping = dict(config["target"]["mapping"])
    if set(observed_mapping) != set(APPROVED_TARGET_MAPPING):
        raise ConfigurationError(
            f"{path}: target.mapping must use exactly the labels "
            f"{sorted(APPROVED_TARGET_MAPPING)}; observed {sorted(observed_mapping)}."
        )
    wrong_values = {
        label: value
        for label, value in observed_mapping.items()
        if not isinstance(value, int)
        or isinstance(value, bool)
        or value != APPROVED_TARGET_MAPPING[label]
    }
    if wrong_values:
        raise ConfigurationError(
            f"{path}: target encoding must be {APPROVED_TARGET_MAPPING} "
            f"('>50K' -> 1, '<=50K' -> 0); mismatched entries {wrong_values}."
        )
    if config["target"].get("positive_label") != ">50K" \
            or config["target"].get("negative_label") != "<=50K":
        raise ConfigurationError(
            f"{path}: target.positive_label must be '>50K' and target.negative_label "
            f"must be '<=50K'; observed {config['target'].get('positive_label')!r} / "
            f"{config['target'].get('negative_label')!r}."
        )

    excluded_sequence = list(config["excluded_predictors"])
    excluded = set(excluded_sequence)
    if not excluded <= set(columns):
        raise ConfigurationError(f"{path}: excluded_predictors contains unknown columns.")
    if len(excluded_sequence) != len(excluded):
        raise ConfigurationError(f"{path}: excluded_predictors contains duplicates.")
    if excluded != APPROVED_EXCLUDED_PREDICTORS:
        raise ConfigurationError(
            f"{path}: excluded_predictors must be exactly "
            f"{sorted(APPROVED_EXCLUDED_PREDICTORS)}; observed {sorted(excluded)}."
        )

    sensitive_config = config["sensitive_attributes"]
    if sensitive_config.get("primary") != APPROVED_PRIMARY_SENSITIVE:
        raise ConfigurationError(
            f"{path}: the primary sensitive attribute must be "
            f"{APPROVED_PRIMARY_SENSITIVE!r}; observed {sensitive_config.get('primary')!r}."
        )
    if sensitive_config.get("secondary") != APPROVED_SECONDARY_SENSITIVE:
        raise ConfigurationError(
            f"{path}: the secondary sensitive attribute must be "
            f"{APPROVED_SECONDARY_SENSITIVE!r}; observed {sensitive_config.get('secondary')!r}."
        )
    if set(sensitive_config["domains"]) != APPROVED_SENSITIVE_ATTRIBUTES:
        raise ConfigurationError(
            f"{path}: sensitive attributes must be exactly "
            f"{sorted(APPROVED_SENSITIVE_ATTRIBUTES)}; observed "
            f"{sorted(sensitive_config['domains'])}."
        )

    for column in sensitive_config["domains"]:
        if column not in columns:
            raise ConfigurationError(f"{path}: sensitive attribute {column!r} not in schema.")
        if column not in excluded:
            raise ConfigurationError(
                f"{path}: sensitive attribute {column!r} must be excluded from the "
                "model predictors while remaining in the cleaned dataset."
            )

    derived_predictors = tuple(
        column for column in columns
        if column != target and column not in excluded
    )
    if derived_predictors != APPROVED_PREDICTORS:
        raise ConfigurationError(
            f"{path}: the schema, target and exclusions must yield exactly the "
            f"{APPROVED_PREDICTOR_COUNT} approved model predictors "
            f"{list(APPROVED_PREDICTORS)}; derived {list(derived_predictors)}."
        )

    proportions = config["split"].get("proportions")
    if not isinstance(proportions, Mapping):
        raise ConfigurationError(
            f"{path}: split.proportions must map partition names to proportions."
        )
    expected_names = set(APPROVED_SPLIT_PROPORTIONS)
    observed_names = set(proportions)
    if observed_names != expected_names:
        raise ConfigurationError(
            f"{path}: split.proportions must define exactly the approved partitions "
            f"{sorted(expected_names)}; missing {sorted(expected_names - observed_names)}, "
            f"unexpected {sorted(observed_names - expected_names)}."
        )
    for name, approved in APPROVED_SPLIT_PROPORTIONS.items():
        value = proportions[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(
                f"{path}: split proportion {name!r} must be a number; observed {value!r}."
            )
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0 or numeric >= 1.0:
            raise ConfigurationError(
                f"{path}: split proportion {name!r} must be a finite number strictly "
                f"between 0 and 1; observed {value!r}."
            )
        if abs(numeric - approved) > 1e-9:
            raise ConfigurationError(
                f"{path}: split proportion {name!r} must be {approved}; "
                f"observed {value!r}."
            )

    seeds = _configured_seeds(config)
    if not seeds:
        raise ConfigurationError(f"{path}: no random seed is configured.")
    non_integer_seeds = {
        name: value
        for name, value in seeds.items()
        if isinstance(value, bool) or not isinstance(value, int)
    }
    if non_integer_seeds:
        raise ConfigurationError(
            f"{path}: every seed must be the integer {APPROVED_RANDOM_SEED}; "
            "fractional, boolean and string values are rejected rather than "
            f"converted: {non_integer_seeds}."
        )
    rejected_seeds = {
        name: value for name, value in seeds.items() if value != APPROVED_RANDOM_SEED
    }
    if rejected_seeds:
        raise ConfigurationError(
            f"{path}: every configured seed must be {APPROVED_RANDOM_SEED}; "
            f"mismatched seeds {rejected_seeds}."
        )


# --------------------------------------------------------------------------- #
# Hashing, counting and acquisition
# --------------------------------------------------------------------------- #


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 checksum of a file as a lowercase hex string."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def count_records(path: Path, has_header_line: bool, encoding: str = "utf-8") -> int:
    """Count non-empty data records, excluding an optional introductory line."""
    with path.open("r", encoding=encoding, newline="") as handle:
        lines = handle.read().split("\n")
    non_empty = sum(1 for line in lines if line.strip())
    return non_empty - 1 if has_header_line else non_empty


def first_line(path: Path, encoding: str = "utf-8") -> str:
    """Return the first line of a text file with the line terminator removed."""
    with path.open("r", encoding=encoding, newline="") as handle:
        return handle.readline().rstrip("\r\n")


def _download(url: str, destination: Path, timeout: int = 120) -> None:
    """Download an archive to ``destination`` using only the standard library."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, \
                destination.open("wb") as target:
            shutil.copyfileobj(response, target)
    except OSError as exc:  # URLError and socket errors are OSError subclasses
        raise AcquisitionError(f"Could not download {url}: {exc}") from exc


def _safe_member_name(name: str) -> str:
    """Reject archive members that would escape the extraction directory."""
    candidate = Path(name)
    if candidate.is_absolute() or candidate.name != name or ".." in candidate.parts:
        raise AcquisitionError(f"Refusing unsafe archive member: {name!r}")
    return candidate.name


def _member_digest(archive: zipfile.ZipFile, member: str) -> str:
    """Return the SHA-256 of an archive member's bytes without extracting it."""
    digest = hashlib.sha256()
    with archive.open(member) as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _recorded_digest(
    recorded: Mapping[str, str] | None, name: str
) -> str | None:
    """Look up a previously recorded digest for ``name``, tolerating absence."""
    if not recorded:
        return None
    value = recorded.get(name)
    return str(value) if value else None


def extract_required_members(
    archive_path: Path,
    raw_dir: Path,
    members: Sequence[str],
    encoding: str = "utf-8",
    *,
    expected_digests: Mapping[str, str] | None = None,
    allow_replace: bool = False,
) -> dict[str, dict[str, Any]]:
    """Extract only the allow-listed members, preserving their original bytes.

    An existing raw file is never deleted or overwritten silently. It is either
    reused (its bytes already match the archive member or the digest recorded in
    the data manifest) or, when the contents genuinely differ, the extraction
    stops and raises :class:`AcquisitionError` unless ``allow_replace`` is True.
    Passing ``allow_replace=True`` is the caller's explicit approval to overwrite.
    """
    if not zipfile.is_zipfile(archive_path):
        raise AcquisitionError(f"Not a readable ZIP archive: {archive_path}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, dict[str, Any]] = {}
    conflicts: list[str] = []
    conflict_names: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        available = {info.filename for info in archive.infolist()}
        missing = [member for member in members if member not in available]
        if missing:
            raise AcquisitionError(f"Archive is missing required members: {missing}")
        for member in members:
            safe_name = _safe_member_name(member)
            target = raw_dir / safe_name
            source_digest = _member_digest(archive, member)

            if target.exists():
                existing_digest = sha256_of_file(target)
                if existing_digest == source_digest:
                    extracted[member] = {
                        "path": target,
                        "bytes": target.stat().st_size,
                        "sha256": existing_digest,
                        "archive_member_sha256": source_digest,
                        "encoding_probe": first_line(target, encoding)[:80],
                        "action": "reused_existing_identical_file",
                    }
                    continue
                conflicts.append(
                    f"{safe_name}: existing sha256 {existing_digest} != archive "
                    f"sha256 {source_digest}"
                )
                conflict_names.add(safe_name)
                if not allow_replace:
                    continue

            with archive.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            written_digest = sha256_of_file(target)
            if written_digest != source_digest:
                raise AcquisitionError(
                    f"{safe_name}: extracted bytes hash to {written_digest}, "
                    f"expected {source_digest}."
                )
            action = (
                "overwritten_with_explicit_approval"
                if safe_name in conflict_names
                else "extracted"
            )
            extracted[member] = {
                "path": target,
                "bytes": target.stat().st_size,
                "sha256": written_digest,
                "archive_member_sha256": source_digest,
                "encoding_probe": first_line(target, encoding)[:80],
                "action": action,
            }

    if conflicts and not allow_replace:
        recorded = {
            member: _recorded_digest(expected_digests, member) for member in conflicts
        }
        raise AcquisitionError(
            "Refusing to modify existing raw dataset files without explicit approval.\n"
            + "\n".join(conflicts)
            + (f"\nPreviously recorded digests: {recorded}" if expected_digests else "")
            + "\nRe-run with explicit approval (CLI: --replace-raw) if the "
            "replacement is intended, or restore the original files."
        )
    return extracted


def acquire_dataset(
    root: Path | str | None = None,
    config: Mapping[str, Any] | None = None,
    archive: Path | str | None = None,
    timeout: int = 120,
    replace_raw: bool = False,
) -> dict[str, Any]:
    """Download (or reuse) the official archive, extract it and write the manifest.

    Existing raw files are reused when their bytes match the archive member and
    are never replaced unless ``replace_raw=True`` (explicit approval).
    """
    resolved_root = resolve_root(root)
    config = dict(config) if config is not None else load_config(resolved_root)
    dataset = config["dataset"]
    raw_dir = resolved_root / config["paths"]["raw_dir"]
    expected_digests = recorded_raw_digests(resolved_root, config)

    with tempfile.TemporaryDirectory(prefix="adult_acquisition_") as tmp:
        archive_path = Path(archive).expanduser().resolve() if archive else Path(tmp) / "adult.zip"
        if not archive_path.is_file():
            _download(dataset["archive_url"], archive_path, timeout=timeout)
        archive_bytes = archive_path.stat().st_size
        archive_sha = sha256_of_file(archive_path)
        extracted = extract_required_members(
            archive_path,
            raw_dir,
            list(dataset["archive_members"]),
            encoding=config["parsing"]["encoding"],
            expected_digests=expected_digests,
            allow_replace=replace_raw,
        )

    manifest = build_data_manifest(
        resolved_root,
        config,
        archive_info={
            "url": dataset["archive_url"],
            "sha256": archive_sha,
            "bytes": archive_bytes,
            "members": list(dataset["archive_members"]),
        },
        extracted=extracted,
    )
    metrics_dir = resolved_root / config["paths"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    write_json(resolved_root / config["paths"]["data_manifest"], manifest)
    return manifest


def recorded_raw_digests(
    root: Path, config: Mapping[str, Any]
) -> dict[str, str]:
    """Return {filename: sha256} from an existing data manifest, if any."""
    manifest_path = root / config["paths"]["data_manifest"]
    if not manifest_path.is_file():
        return {}
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
    except (OSError, ValueError):
        return {}
    files = previous.get("files") or {}
    return {
        name: str(meta["sha256"])
        for name, meta in files.items()
        if isinstance(meta, Mapping) and meta.get("sha256")
    }


def verify_raw_integrity(
    root: Path | str | None,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify every raw dataset file against the acquisition manifest.

    The manifest is the immutable record of the bytes the project accepted, so
    this check reads it and never rewrites or regenerates it. A checksum
    mismatch means the raw files are no longer the ones the project was built
    on, and loading stops instead of silently analysing different data.
    """
    resolved_root = resolve_root(root)
    manifest_path = resolved_root / config["paths"]["data_manifest"]
    if not manifest_path.is_file():
        raise RawIntegrityError(
            f"Acquisition manifest not found: {manifest_path}. Run 'acquire' first; "
            "validation never synthesises or regenerates the manifest."
        )
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise RawIntegrityError(
            f"Acquisition manifest is unreadable: {manifest_path}: {exc}"
        ) from exc

    recorded = manifest.get("files")
    if not isinstance(recorded, Mapping) or not recorded:
        raise RawIntegrityError(
            f"{manifest_path} does not record any raw file fingerprints."
        )

    verified: dict[str, Any] = {}
    for name, meta in config["dataset"]["files"].items():
        path = resolved_root / meta["raw_path"]
        if not path.is_file():
            raise AcquisitionError(
                f"Raw dataset file is missing: {path}. Run 'acquire' first."
            )
        entry = recorded.get(name)
        if not isinstance(entry, Mapping) or not entry.get("sha256"):
            raise RawIntegrityError(
                f"{manifest_path} records no sha256 fingerprint for {name!r}, so the "
                "file cannot be verified against the acquisition."
            )
        expected_sha = str(entry["sha256"])
        observed_sha = sha256_of_file(path)
        if observed_sha != expected_sha:
            raise RawIntegrityError(
                f"Raw file checksum mismatch for {name!r}: the manifest records "
                f"{expected_sha} but the file hashes to {observed_sha}. The raw file "
                "changed after acquisition; restore the original file (the manifest "
                "is not regenerated to accept different bytes)."
            )
        observed_bytes = path.stat().st_size
        expected_bytes = entry.get("bytes")
        if expected_bytes is not None and int(expected_bytes) != observed_bytes:
            raise RawIntegrityError(
                f"Raw file size mismatch for {name!r}: the manifest records "
                f"{int(expected_bytes)} bytes but the file has {observed_bytes}."
            )
        verified[name] = {
            "sha256": observed_sha,
            "bytes": int(observed_bytes),
            "role": meta["role"],
            "matches_manifest": True,
        }

    return {
        "verified": True,
        "manifest": str(config["paths"]["data_manifest"]),
        "source": "outputs/metrics/data_manifest.json written by acquisition",
        "files": verified,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON with stable formatting and UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def build_data_manifest(
    root: Path,
    config: Mapping[str, Any],
    archive_info: Mapping[str, Any] | None = None,
    extracted: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the acquisition manifest for outputs/metrics/data_manifest.json."""
    dataset = config["dataset"]
    raw_dir = root / config["paths"]["raw_dir"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    files: dict[str, Any] = {}
    total_records = 0
    for name, meta in dataset["files"].items():
        path = raw_dir / name
        if not path.is_file():
            raise AcquisitionError(f"Expected raw file is absent: {path}")
        observed = (
            count_records(path, bool(meta.get("has_header_line", False)), config["parsing"]["encoding"])
            if meta.get("expected_records") is not None
            else None
        )
        expected = meta.get("expected_records")
        if expected is not None:
            if observed != expected:
                raise RecordCountError(
                    f"{name}: expected {expected} records, observed {observed}."
                )
            total_records += observed
        files[name] = {
            "relative_path": meta["raw_path"],
            "role": meta["role"],
            "bytes": path.stat().st_size,
            "sha256": sha256_of_file(path),
            "expected_records": expected,
            "observed_records": observed,
            "has_header_line": bool(meta.get("has_header_line", False)),
        }

    combined_expected = dataset.get("expected_combined_records")
    if combined_expected is not None and total_records != combined_expected:
        raise RecordCountError(
            f"Combined record count {total_records} != expected {combined_expected}."
        )

    return {
        "manifest_version": "1.0",
        "generated_at_utc": now.isoformat(),
        "acquisition_date_utc": now.date().isoformat(),
        "stage": config["project"]["stage"],
        "task": config["project"]["task"],
        "dataset": {
            "name": dataset["name"],
            "dataset_page_url": dataset["dataset_page_url"],
            "archive_url": dataset["archive_url"],
            "license": dataset["license"],
            "attribution": dataset["attribution"],
            "citation": dataset["citation"],
        },
        "archive": dict(archive_info) if archive_info else None,
        "files": files,
        "record_counts": {
            "adult.data": files["adult.data"]["observed_records"],
            "adult.test": files["adult.test"]["observed_records"],
            "combined": total_records,
            "expected_combined": combined_expected,
        },
        "checksum_statement": (
            "SHA-256 values were computed locally from the extracted files. They are "
            "reproducibility fingerprints for this project and are NOT independently "
            "verified publisher checksums."
        ),
        "attribution_statement": (
            f"{dataset['name']} is distributed by the UCI Machine Learning Repository "
            f"under the {dataset['license']} licence. "
            f"Source: {dataset['dataset_page_url']}"
        ),
        "extraction": {
            "members_written": sorted(extracted) if extracted else [],
            "members_ignored": ["Index", "old.adult.names"],
            "raw_files_modified": sorted(
                name
                for name, meta in (extracted or {}).items()
                if str(meta.get("action", "")).startswith("overwritten")
            ),
            "members_reused": sorted(
                name
                for name, meta in (extracted or {}).items()
                if str(meta.get("action", "")).startswith("reused")
            ),
            "overwrite_policy": (
                "Existing raw files are reused when their bytes match the archive "
                "member; replacement requires explicit approval (--replace-raw)."
            ),
        },
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "platform": platform.platform(),
        },
    }


# --------------------------------------------------------------------------- #
# Raw reading: delimiters, whitespace, missing markers
# --------------------------------------------------------------------------- #


def verify_row_widths(
    path: Path,
    *,
    expected_fields: int,
    has_header_line: bool,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> dict[str, Any]:
    """Check every physical data line has exactly ``expected_fields`` fields.

    A short or long line is reported with its physical 1-based line number
    instead of being skipped, so a malformed record can never shift the
    positional ``record_id`` of every later record without notice.
    """
    with path.open("r", encoding=encoding, newline="") as handle:
        physical_lines = handle.read().split("\n")

    data_lines: list[tuple[int, str]] = []
    for number, line in enumerate(physical_lines, start=1):
        if not line.strip():
            continue
        data_lines.append((number, line))
    if has_header_line:
        data_lines = data_lines[1:]

    malformed: list[dict[str, Any]] = []
    for number, line in data_lines:
        width = len(line.split(delimiter))
        if width != expected_fields:
            malformed.append({"line_number": number, "field_count": width})
    if malformed:
        preview = malformed[:5]
        raise SchemaError(
            f"{path.name}: {len(malformed)} row(s) do not contain exactly "
            f"{expected_fields} fields: {preview}"
        )
    return {
        "file": path.name,
        "data_rows": len(data_lines),
        "field_count": expected_fields,
        "malformed_rows": 0,
    }


def verify_introductory_line(path: Path, meta: Mapping[str, Any], encoding: str = "utf-8") -> None:
    """Confirm the introductory line of a file with a header before skipping it."""
    if not meta.get("has_header_line"):
        return
    expected = list(meta.get("header_line_values") or [])
    observed = first_line(path, encoding)
    if expected and observed not in expected:
        raise SchemaError(
            f"{path.name}: unexpected introductory line {observed!r}; expected one of {expected}."
        )


def read_raw_file(
    path: Path,
    *,
    has_header_line: bool,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Parse one raw Adult file into a string-typed frame with 15 raw columns.

    Whitespace is stripped, exact missing-value markers become pd.NA and the
    introductory line of ``adult.test`` is skipped. Original file bytes are
    never rewritten.
    """
    parsing = config["parsing"]
    columns = list(config["schema"]["columns"])
    markers = list(parsing["missing_value_markers"])
    encoding = parsing["encoding"]

    verify_introductory_line(path, {"has_header_line": has_header_line,
                                    "header_line_values": config["dataset"]["files"].get(
                                        path.name, {}).get("header_line_values")}, encoding)

    width_check = verify_row_widths(
        path,
        expected_fields=len(columns),
        has_header_line=has_header_line,
        delimiter=parsing["delimiter"],
        encoding=encoding,
    )

    try:
        frame = pd.read_csv(
            path,
            header=None,
            names=columns,
            dtype="string",
            keep_default_na=False,
            sep=parsing["delimiter"],
            skipinitialspace=bool(parsing["skip_initial_space"]),
            skiprows=1 if has_header_line else 0,
            skip_blank_lines=True,
            encoding=encoding,
            on_bad_lines="error",
        )
    except pd.errors.ParserError as exc:
        raise SchemaError(
            f"{path.name}: records do not contain exactly {len(columns)} fields: {exc}"
        ) from exc

    if list(frame.columns) != columns:
        raise SchemaError(
            f"{path.name}: parsed columns {list(frame.columns)} != expected {columns}."
        )
    if len(frame) != width_check["data_rows"]:
        raise SchemaError(
            f"{path.name}: parsed {len(frame)} row(s) but the file contains "
            f"{width_check['data_rows']} data line(s); record_id alignment would "
            "be lost, so the file is rejected."
        )

    if bool(parsing.get("strip_whitespace", True)):
        frame = frame.apply(lambda series: series.str.strip())

    for marker in markers:
        frame = frame.apply(lambda series: series.mask(series.isin([marker])))

    return frame.astype("string")


def convert_numerical_columns(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> pd.DataFrame:
    """Coerce the configured numerical columns to non-null integer dtype."""
    result = frame.copy()
    for column in config["schema"]["numerical_columns"]:
        series = result[column]
        coerced = pd.to_numeric(series, errors="coerce")
        unparseable = series[series.notna() & coerced.isna()]
        if not unparseable.empty:
            offenders = list(dict.fromkeys(unparseable.tolist()))[:5]
            raise NumericFieldError(
                f"Column {column!r} has non-numeric values at rows "
                f"{list(unparseable.index[:5])}: {offenders}"
            )
        if coerced.isna().any():
            rows = list(coerced.index[coerced.isna()][:5])
            raise NumericFieldError(
                f"Column {column!r} has {int(coerced.isna().sum())} missing value(s), "
                f"e.g. rows {rows}. Numerical fields must be complete."
            )
        fractional = coerced.round() != coerced
        if fractional.any():
            rows = list(coerced.index[fractional][:5])
            raise NumericFieldError(
                f"Column {column!r} contains non-integral values at rows {rows}."
            )
        result[column] = coerced.astype("int64")
    return result


# --------------------------------------------------------------------------- #
# Stable record identifiers and schema validation
# --------------------------------------------------------------------------- #


def assign_record_identifiers(frame: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Attach a stable identifier and provenance metadata to every record.

    ``record_id`` is ``<source file>:<zero-based data-row index>``. It depends
    only on the source file and the position within that file, so it survives
    re-runs, re-ordering of the frame and later partitioning.
    """
    if len(frame) == 0:
        raise SchemaError(f"{source_name}: refusing to identify an empty frame.")
    result = frame.copy()
    # Positions are plain Python lists so they are written positionally. A pandas
    # Series would be aligned on the frame's index and would leave the provenance
    # column missing whenever that index is not 0..n-1.
    positions = list(range(len(result)))
    result.insert(0, RECORD_ID_COLUMN, [f"{source_name}:{index:06d}" for index in positions])
    result.insert(1, SOURCE_FILE_COLUMN, source_name)
    result.insert(2, SOURCE_ROW_COLUMN, positions)
    return result


def validate_record_identifiers(
    frame: pd.DataFrame,
    allowed_sources: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Confirm identifiers are present, unique and consistent with provenance.

    Provenance is checked as a whole: no metadata may be missing, every source
    file must be one that was actually acquired (``allowed_sources``), row
    numbers must be non-negative integers, each ``record_id`` must encode
    exactly its own source file and row number, and no two records may share a
    source-file / source-row pair.
    """
    missing_columns = [column for column in METADATA_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise SchemaError(f"Missing metadata columns: {missing_columns}")

    identifiers = frame[RECORD_ID_COLUMN].astype("string")
    sources = frame[SOURCE_FILE_COLUMN].astype("string")
    row_numbers = frame[SOURCE_ROW_COLUMN]

    if identifiers.isna().any() or identifiers.empty:
        raise SchemaError("record_id contains missing values.")
    missing_sources = int((sources.fillna("").str.strip() == "").sum())
    if missing_sources:
        raise SchemaError(f"source_file contains {missing_sources} missing value(s).")
    if row_numbers.isna().any():
        raise SchemaError(
            f"source_row_number contains {int(row_numbers.isna().sum())} missing value(s)."
        )

    duplicate_ids = identifiers[identifiers.duplicated()].tolist()
    if duplicate_ids:
        raise SchemaError(f"record_id is not unique: {duplicate_ids[:5]}")

    if not pd.api.types.is_integer_dtype(row_numbers):
        raise SchemaError(
            f"source_row_number must be an integer column; observed dtype "
            f"{row_numbers.dtype}."
        )
    negative = row_numbers[row_numbers < 0]
    if not negative.empty:
        raise SchemaError(
            f"source_row_number contains {int(len(negative))} negative value(s): "
            f"{negative.tolist()[:5]}"
        )

    if allowed_sources is None:
        allowed = sorted(set(sources.tolist()))
    else:
        allowed = sorted({str(name) for name in allowed_sources})
        unexpected_sources = sorted(set(sources.tolist()) - set(allowed))
        if unexpected_sources:
            raise SchemaError(
                f"source_file contains file(s) that were not acquired: "
                f"{unexpected_sources}; expected a subset of {allowed}."
            )

    observed_ids = identifiers.tolist()
    source_values = sources.tolist()
    row_values = [int(value) for value in row_numbers.tolist()]
    expected_ids = [
        f"{source}:{row:06d}" for source, row in zip(source_values, row_values)
    ]
    disagreements = [
        {"record_id": observed_ids[index], "expected": expected_ids[index]}
        for index in range(len(observed_ids))
        if observed_ids[index] != expected_ids[index]
    ]
    if disagreements:
        raise SchemaError(
            f"{len(disagreements)} record_id value(s) do not agree with their source "
            f"metadata: {disagreements[:3]}"
        )

    pairs = list(zip(source_values, row_values))
    if len(set(pairs)) != len(pairs):
        raise SchemaError(
            "source_file and source_row_number combinations are not unique; "
            "the same source row is identified more than once."
        )

    return {
        "unique_identifiers": bool(identifiers.is_unique),
        "identifier_count": int(identifiers.size),
        "identifier_pattern": "<source_file>:<zero_based_row_index>",
        "sources": {
            str(k): int(v) for k, v in frame[SOURCE_FILE_COLUMN].value_counts().items()
        },
        "allowed_sources": allowed,
        "missing_metadata": 0,
        "negative_row_numbers": 0,
        "identifier_provenance_mismatches": 0,
        "duplicate_source_row_pairs": 0,
    }


def validate_schema(frame: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the column schema exactly against the approved 15 columns."""
    expected_raw = list(config["schema"]["columns"])
    missing = [column for column in expected_raw if column not in frame.columns]
    if missing:
        raise SchemaError(f"Schema is missing required columns: {missing}")
    unexpected = [
        column
        for column in frame.columns
        if column not in expected_raw and column not in METADATA_COLUMNS
    ]
    if unexpected:
        raise SchemaError(f"Schema contains unexpected columns: {unexpected}")
    observed_raw = [column for column in frame.columns if column in expected_raw]
    if observed_raw != expected_raw:
        raise SchemaError(
            f"Raw column order {observed_raw} does not match the approved order {expected_raw}."
        )
    if frame.empty:
        raise SchemaError("Dataset contains no observations.")
    all_null_rows = frame.index[frame[expected_raw].isna().all(axis=1)].tolist()
    if all_null_rows:
        raise SchemaError(
            f"{len(all_null_rows)} row(s) are entirely missing, e.g. {all_null_rows[:5]}."
        )
    return {
        "passed": True,
        "expected_columns": expected_raw,
        "observed_columns": list(frame.columns),
        "metadata_columns": list(METADATA_COLUMNS),
        "row_count": int(len(frame)),
    }


# --------------------------------------------------------------------------- #
# Field-level integrity validation
# --------------------------------------------------------------------------- #


def validate_numerical_fields(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Check integer dtype and approved value ranges for every numerical field."""
    ranges = config["schema"]["numerical_ranges"]
    summary: dict[str, Any] = {}
    for column in config["schema"]["numerical_columns"]:
        series = frame[column]
        if not pd.api.types.is_integer_dtype(series):
            raise NumericFieldError(
                f"Column {column!r} has dtype {series.dtype}, expected an integer dtype."
            )
        lower = int(ranges[column]["min"])
        upper = int(ranges[column]["max"])
        outside = series[(series < lower) | (series > upper)]
        if not outside.empty:
            raise NumericFieldError(
                f"Column {column!r} has {len(outside)} value(s) outside [{lower}, {upper}], "
                f"e.g. rows {list(outside.index[:5])}."
            )
        summary[column] = {
            "dtype": str(series.dtype),
            "min": int(series.min()),
            "max": int(series.max()),
            "approved_range": [lower, upper],
            "missing": 0,
            "out_of_range": 0,
        }
    return summary


def validate_sensitive_attributes(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Confirm sensitive attributes are complete and drawn from known categories."""
    domains = config["sensitive_attributes"]["domains"]
    summary: dict[str, Any] = {}
    for column, allowed in domains.items():
        if column not in frame.columns:
            raise SensitiveAttributeError(f"Sensitive attribute {column!r} is absent.")
        series = frame[column]
        missing = int(series.isna().sum())
        if missing:
            raise SensitiveAttributeError(
                f"Sensitive attribute {column!r} has {missing} missing value(s); "
                "completeness is required for fairness analysis."
            )
        unexpected = sorted(set(series.unique()) - set(allowed))
        if unexpected:
            raise SensitiveAttributeError(
                f"Sensitive attribute {column!r} contains unknown categories: {unexpected}"
            )
        counts = series.value_counts()
        total = int(counts.sum())
        summary[column] = {
            "missing": 0,
            "counts": {str(key): int(value) for key, value in counts.items()},
            "proportions": {
                str(key): round(int(value) / total, 6) for key, value in counts.items()
            },
        }
    return summary


# --------------------------------------------------------------------------- #
# Target encoding and predictor policy
# --------------------------------------------------------------------------- #


def validate_categorical_domains(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Check categorical predictor values against their configured domains.

    Only the approved model predictors are checked, so the target and the two
    sensitive attributes keep their existing, stricter validation. Legitimate
    missing values are preserved untouched: this check never imputes, recodes
    or groups categories, it only reports counts.
    """
    domains = config["schema"].get("categorical_domains") or {}
    summary: dict[str, Any] = {}
    for column in model_predictor_columns(config):
        if column not in domains:
            continue
        allowed = list(domains[column])
        series = frame[column]
        observed = series.dropna().astype("string")
        empty_strings = int((observed.str.strip() == "").sum())
        if empty_strings:
            raise CategoricalDomainError(
                f"Categorical predictor {column!r} contains {empty_strings} empty "
                "string value(s); an empty string is not a configured category."
            )
        unexpected = sorted(set(observed.tolist()) - set(allowed))
        if unexpected:
            raise CategoricalDomainError(
                f"Categorical predictor {column!r} contains value(s) outside its "
                f"configured domain: {unexpected}"
            )
        counts = observed.value_counts()
        summary[column] = {
            "allowed_category_count": len(allowed),
            "observed_category_count": int(counts.size),
            "missing": int(series.isna().sum()),
            "empty_strings": 0,
            "unexpected_categories": 0,
            "counts": {str(key): int(value) for key, value in counts.items()},
        }
    return summary


def model_predictor_columns(config: Mapping[str, Any]) -> list[str]:
    """Return the approved model predictors: raw columns minus target and exclusions."""
    target = config["target"]["column"]
    excluded = set(config["excluded_predictors"])
    return [
        column
        for column in config["schema"]["columns"]
        if column != target and column not in excluded
    ]


def encode_target(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalise target labels (trailing period, whitespace) and encode to 1/0."""
    target = config["target"]["column"]
    mapping = dict(config["target"]["mapping"])
    suffix = config["parsing"].get("target_label_period_suffix", "")
    dtype = config["target"].get("encoded_dtype", "int8")

    labels = frame[target].astype("string")
    if labels.isna().any():
        rows = list(frame.index[labels.isna()][:5])
        raise TargetLabelError(
            f"Target column {target!r} has {int(labels.isna().sum())} missing value(s), "
            f"e.g. rows {rows}."
        )

    raw_counts = Counter(labels.tolist())
    normalised = labels.str.strip()
    if suffix:
        normalised = normalised.str.removesuffix(suffix).str.strip()

    label_counts = Counter(normalised.tolist())
    unexpected = {label: count for label, count in label_counts.items() if label not in mapping}
    if unexpected:
        raise TargetLabelError(
            f"Unrecognised target label(s) {unexpected}; approved labels are {sorted(mapping)}."
        )

    encoded = pd.Series(
        [mapping[value] for value in normalised.tolist()],
        index=frame.index,
        dtype=dtype,
        name=target,
    )
    result = frame.copy()
    result[target] = encoded
    info = {
        "column": target,
        "mapping": mapping,
        "positive_definition": config["target"]["positive_definition"],
        "raw_label_counts": {str(k): int(v) for k, v in raw_counts.items()},
        "normalised_label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "encoded_counts": {
            "1": int((encoded == 1).sum()),
            "0": int((encoded == 0).sum()),
        },
        "encoded_proportions": {
            "positive": round(float((encoded == 1).mean()), 6),
            "negative": round(float((encoded == 0).mean()), 6),
        },
        "dtype": dtype,
        "period_suffix_removed": bool(suffix),
    }
    return result, info


# --------------------------------------------------------------------------- #
# Dataset loading orchestrator
# --------------------------------------------------------------------------- #


def missing_value_summary(frame: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, Any]:
    """Count missing values per raw column, overall and per source file."""
    per_column: dict[str, Any] = {}
    rows_with_missing = 0
    for column in config["schema"]["columns"]:
        series = frame[column]
        total = int(series.isna().sum())
        by_source = {
            str(source): int(sub.isna().sum())
            for source, sub in frame.groupby(SOURCE_FILE_COLUMN)[column]
        }
        per_column[column] = {
            "missing": total,
            "proportion": round(total / len(frame), 6),
            "by_source": by_source,
        }
    rows_with_missing = int(frame[list(config["schema"]["columns"])].isna().any(axis=1).sum())
    return {
        "markers_replaced": list(config["parsing"]["missing_value_markers"]),
        "columns_with_missing": sorted(
            column for column, stats in per_column.items() if stats["missing"]
        ),
        "rows_with_any_missing": rows_with_missing,
        "rows_complete": int(len(frame) - rows_with_missing),
        "per_column": per_column,
    }


def prepare_dataset(
    config: Mapping[str, Any] | None = None,
    root: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load both raw files, validate them and return the cleaned combined frame."""
    resolved_root = resolve_root(root)
    config = config if config is not None else load_config(resolved_root)

    # Verify the raw bytes against the acquisition manifest before parsing any of
    # them, so a modified file can never be analysed as if it were the original.
    integrity_info = verify_raw_integrity(resolved_root, config)

    frames: list[pd.DataFrame] = []
    file_info: dict[str, Any] = {}
    for name, meta in config["dataset"]["files"].items():
        if meta["role"] == "documentation":
            continue
        path = resolved_root / meta["raw_path"]
        if not path.is_file():
            raise AcquisitionError(
                f"Raw dataset file is missing: {path}. Run 'acquire' first."
            )
        frame = read_raw_file(path, has_header_line=meta["has_header_line"], config=config)
        expected = meta.get("expected_records")
        if expected is not None and len(frame) != expected:
            raise RecordCountError(
                f"{name}: expected {expected} records, parsed {len(frame)}."
            )
        file_info[name] = {
            "role": meta["role"],
            "records": int(len(frame)),
            "bytes": path.stat().st_size,
            "sha256": sha256_of_file(path),
            "has_header_line": bool(meta.get("has_header_line", False)),
        }
        frames.append(assign_record_identifiers(frame, name))

    if not frames:
        raise AcquisitionError("No raw data files were configured for loading.")

    combined = pd.concat(frames, ignore_index=True)
    schema_info = validate_schema(combined, config)
    combined = convert_numerical_columns(combined, config)
    numerical_info = validate_numerical_fields(combined, config)
    sensitive_info = validate_sensitive_attributes(combined, config)
    categorical_info = validate_categorical_domains(combined, config)
    combined, target_info = encode_target(combined, config)
    identifier_info = validate_record_identifiers(combined, list(file_info))

    info: dict[str, Any] = {
        "files": file_info,
        "raw_integrity": integrity_info,
        "categorical": categorical_info,
        "raw_records": int(sum(entry["records"] for entry in file_info.values())),
        "cleaned_records": int(len(combined)),
        "schema": schema_info,
        "numerical": numerical_info,
        "sensitive": sensitive_info,
        "target": target_info,
        "identifiers": identifier_info,
        "predictors": model_predictor_columns(config),
        "excluded_predictors": list(config["excluded_predictors"]),
        "missing_values": missing_value_summary(combined, config),
    }
    return combined, info


# --------------------------------------------------------------------------- #
# Duplicate and conflicting-label investigation
# --------------------------------------------------------------------------- #

MISSING_SENTINEL = "<missing>"


def profile_keys(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Build comparable profile tuples for ``columns`` with one missing convention.

    Missing values collapse to a single explicit sentinel, so two records with a
    missing value in the same field are treated as identical in that field.
    """
    parts: list[list[str]] = []
    for column in columns:
        series = frame[column]
        if pd.api.types.is_integer_dtype(series):
            parts.append(series.astype(str).tolist())
        else:
            parts.append(series.fillna(MISSING_SENTINEL).astype(str).tolist())
    return pd.Series(list(zip(*parts)), index=frame.index, dtype=object)


def duplicate_report(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    description: str,
) -> dict[str, Any]:
    """Describe duplicate rows, distinct groups and excess repetitions."""
    keys = profile_keys(frame, columns)
    counts = keys.value_counts()
    total = int(len(frame))
    groups = int(counts.size)
    repeated = counts[counts > 1]
    distribution = Counter(int(size) for size in counts.tolist())
    return {
        "description": description,
        "columns": list(columns),
        "column_count": len(columns),
        "records": total,
        "uniquely_identified_by": "profile tuple; metadata and record_id excluded",
        "distinct_profile_groups": groups,
        "duplicate_row_count": total - groups,
        "repeated_group_count": int(repeated.size),
        "max_group_size": int(counts.max()) if groups else 0,
        "records_in_repeated_groups": int(repeated.sum()),
        "excess_rows_beyond_first": total - groups,
        "singleton_group_count": int(distribution.get(1, 0)),
        "group_size_distribution": {
            str(size): int(count) for size, count in sorted(distribution.items())
        },
        "missing_values_treated_as_equal": True,
        "definitions": {
            "duplicate_row_count": (
                "records that can be dropped while keeping one representative of "
                "each distinct profile; equals excess repetitions"
            ),
            "repeated_group_count": "distinct profiles observed more than once",
            "excess_rows_beyond_first": "records minus distinct profiles",
        },
    }


def conflicting_label_report(
    frame: pd.DataFrame,
    columns: Sequence[str],
    target: str,
    *,
    sample_limit: int = 10,
) -> dict[str, Any]:
    """Find predictor-profile groups whose target labels disagree."""
    working = frame[[*METADATA_COLUMNS, *columns, target]].copy()
    working["_profile_key"] = profile_keys(frame, columns)
    grouped = working.groupby("_profile_key", sort=False)[target]
    sizes = grouped.size()
    distinct_labels = grouped.nunique()
    conflicting = distinct_labels[distinct_labels > 1]
    conflicting_keys = set(conflicting.index)

    involved = working["_profile_key"].map(conflicting_keys.__contains__)
    involved_records = int(involved.sum())

    samples: list[dict[str, Any]] = []
    if conflicting_keys:
        ordered = sizes.loc[list(conflicting.index)].sort_values(ascending=False)
        for key in list(ordered.index)[:sample_limit]:
            block = working[working["_profile_key"] == key]
            samples.append(
                {
                    "profile": {column: value for column, value in zip(columns, key)},
                    "group_size": int(len(block)),
                    "target_counts": {
                        str(label): int(count)
                        for label, count in block[target].value_counts().items()
                    },
                    "record_ids": block[RECORD_ID_COLUMN].tolist()[:10],
                    "source_files": sorted(block[SOURCE_FILE_COLUMN].unique().tolist()),
                }
            )

    by_source = {
        str(source): int(count)
        for source, count in working.loc[involved, SOURCE_FILE_COLUMN].value_counts().items()
    }
    return {
        "description": (
            "predictor-profile groups (ten approved model predictors) whose target "
            "labels are not identical"
        ),
        "columns": list(columns),
        "target": target,
        "conflicting_group_count": int(conflicting.size),
        "records_in_conflicting_groups": involved_records,
        "records_in_conflicting_groups_by_source": by_source,
        "max_conflicting_group_size": (
            int(sizes.loc[list(conflicting.index)].max()) if conflicting.size else 0
        ),
        "conflicting_groups_share_predictors_only": True,
        "interpretation": (
            "Predictor-identical records with different labels are not evidence of "
            "corrupted or erroneous labels. Distinct individuals can share every "
            "recorded predictor value (the file records only 14 attributes per "
            "person), so a conflicting group may simply be different people with "
            "different incomes and nothing in the recorded fields to separate them."
        ),
        "consequence": (
            "Because the group members are indistinguishable to a model built on "
            "these predictors, group-aware splitting must keep each group in one "
            "partition. No observation is removed in S04.3, and the irreducible "
            "label ambiguity of these groups is a property of the data that must be "
            "reported and accepted rather than treated as a defect to clean."
        ),
        "samples": samples,
    }


def source_overlap_report(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    description: str,
) -> dict[str, Any]:
    """Measure profile overlap between the original UCI train and test files."""
    keys = profile_keys(frame, columns)
    working = pd.DataFrame(
        {"_profile_key": keys, SOURCE_FILE_COLUMN: frame[SOURCE_FILE_COLUMN].to_numpy()},
        index=frame.index,
    )
    per_key_sources = working.groupby("_profile_key", sort=False)[SOURCE_FILE_COLUMN].agg(
        lambda values: sorted(set(values))
    )
    shared_keys = per_key_sources[per_key_sources.map(len) > 1]
    shared_set = set(shared_keys.index)

    in_shared = working["_profile_key"].map(shared_set.__contains__)
    by_source = {
        str(source): int(count)
        for source, count in working.loc[in_shared, SOURCE_FILE_COLUMN].value_counts().items()
    }
    group_sizes = working.loc[in_shared, "_profile_key"].value_counts()

    return {
        "description": description,
        "columns": list(columns),
        "profiles_present_in_both_files": int(shared_keys.size),
        "records_in_shared_profiles": int(in_shared.sum()),
        "records_in_shared_profiles_by_source": by_source,
        "max_shared_group_size": int(group_sizes.max()) if group_sizes.size else 0,
        "interpretation": (
            "A non-zero overlap is a potential leakage risk in the original UCI "
            "train/test division: the same recorded profile (and possibly the same "
            "individual, though the files carry no person identifier that could "
            "confirm it) appears in both files. It is not proof of duplicated "
            "people, and it does not affect this single pooled dataset directly; it "
            "does mean these groups must stay together when the project builds its "
            "own partitions, and that any published UCI train/test result should be "
            "read with that overlap in mind."
        ),
    }


def investigate_duplicates(
    frame: pd.DataFrame, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Run every authorised duplicate check and return a JSON-ready report."""
    predictors = model_predictor_columns(config)
    raw_columns = list(config["schema"]["columns"])
    target = config["target"]["column"]

    full_record = duplicate_report(
        frame,
        raw_columns,
        description=(
            "exact full-record duplicates across all 15 raw columns "
            "(record_id and source metadata excluded)"
        ),
    )
    predictor_profile = duplicate_report(
        frame,
        predictors,
        description="identical profiles across the ten approved model predictors",
    )
    return {
        "predictor_columns": predictors,
        "excluded_from_profiles": list(config["excluded_predictors"]),
        "prediction_target_excluded_from_profile": target,
        "full_record_duplicates": full_record,
        "predictor_profile_duplicates": predictor_profile,
        "conflicting_labels": conflicting_label_report(frame, predictors, target),
        "source_overlap_predictor_profile": source_overlap_report(
            frame,
            predictors,
            description="predictor-profile overlap between adult.data and adult.test",
        ),
        "source_overlap_full_record": source_overlap_report(
            frame,
            raw_columns,
            description="full-record overlap between adult.data and adult.test",
        ),
        "distinctions": {
            "duplicate_rows": "records beyond the first representative of a profile",
            "duplicate_groups": "distinct profiles that occur more than once",
            "excess_repeated_rows": "records minus distinct profiles",
            "conflicting_groups": (
                "predictor-identical groups whose labels disagree; a subset of the "
                "predictor-profile duplicate groups, not a separate kind of duplicate"
            ),
        },
        "action_taken": "None. No observations were removed and no partitions were created.",
    }


# --------------------------------------------------------------------------- #
# Quality report
# --------------------------------------------------------------------------- #


def build_quality_report(
    root: Path | str | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the dataset and assemble outputs/metrics/data_quality_report.json."""
    resolved_root = resolve_root(root)
    config = config if config is not None else load_config(resolved_root)
    frame, info = prepare_dataset(config, resolved_root)
    duplicates = investigate_duplicates(frame, config)
    now = datetime.now(timezone.utc).replace(microsecond=0)

    return {
        "report_version": "1.0",
        "generated_at_utc": now.isoformat(),
        "stage": config["project"]["stage"],
        "task": config["project"]["task"],
        "scope": (
            "S04.3 deterministic integrity validation, provenance and duplicate "
            "investigation. Substantive EDA belongs to S04.4."
        ),
        "config_path": config["paths"]["config"],
        "random_seed": config["random_seed"],
        "dataset": {
            "name": config["dataset"]["name"],
            "source": config["dataset"]["dataset_page_url"],
            "license": config["dataset"]["license"],
            "files": info["files"],
            "raw_records": info["raw_records"],
            "cleaned_records": info["cleaned_records"],
            "records_preserved": info["raw_records"] == info["cleaned_records"],
            "columns": list(config["schema"]["columns"]),
        },
        "validation": {
            "schema": info["schema"],
            "numerical_fields": info["numerical"],
            "sensitive_attributes": info["sensitive"],
            "categorical_domains": info["categorical"],
            "raw_integrity": info["raw_integrity"],
            "target": info["target"],
            "record_identifiers": info["identifiers"],
            "overall_passed": True,
        },
        "predictor_policy": {
            "model_predictors": info["predictors"],
            "model_predictor_count": len(info["predictors"]),
            "excluded_predictors": info["excluded_predictors"],
            "exclusion_rationale": config.get("exclusion_rationale", {}),
            "retained_but_not_predictors": [
                column
                for column in config["schema"]["columns"]
                if column in config["excluded_predictors"]
            ],
            "metadata_columns_not_predictors": list(METADATA_COLUMNS),
        },
        "missing_values": info["missing_values"],
        "duplicates": duplicates,
        "declared_split": {
            "proportions": config["split"]["proportions"],
            "strategy": config["split"]["strategy"],
            "seed": config["random_seed"],
            "executed": False,
            "note": "Declared only; partitioning is out of scope for MIN-TASK-004.",
        },
        "actions_not_taken": [
            "No dataset partitions were created.",
            "No duplicates were removed.",
            "No preprocessing transformations were fitted.",
            "No models were trained.",
            "No fairness metrics or mitigation were implemented.",
        ],
        "notes": [
            "Record identifiers are '<source_file>:<zero_based_row_index>' and are "
            "reproducible from the immutable raw files.",
            "Missing values are represented as NA and collapse to a single sentinel "
            "when profiles are compared, so identical profiles are counted "
            "consistently.",
            "The ten model predictors exclude sex, race, fnlwgt and education-num; "
            "those columns remain in the cleaned frame for fairness analysis.",
        ],
    }


def write_quality_report(
    root: Path | str | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build the quality report and persist it to outputs/metrics/."""
    resolved_root = resolve_root(root)
    config = config if config is not None else load_config(resolved_root)
    report = build_quality_report(resolved_root, config)
    path = resolved_root / config["paths"]["data_quality_report"]
    write_json(path, report)
    return path, report


# --------------------------------------------------------------------------- #
# Command line interface
# --------------------------------------------------------------------------- #


def _print_summary(info: Mapping[str, Any]) -> None:
    """Print a compact integrity summary for console verification."""
    print(f"raw records      : {info['raw_records']}")
    print(f"cleaned records  : {info['cleaned_records']}")
    for name, meta in info["files"].items():
        print(f"  {name:<12}: {meta['records']} records, {meta['bytes']} bytes")
    target = info["target"]
    print(f"target counts    : {target['encoded_counts']}")
    for column, stats in info["sensitive"].items():
        print(f"sensitive {column:<6}: {stats['counts']} (missing={stats['missing']})")
    print(f"model predictors : {len(info['predictors'])} -> {info['predictors']}")
    integrity = info.get("raw_integrity")
    if integrity:
        print(f"raw integrity    : sha256 verified for {len(integrity['files'])} file(s) against manifest")
    print("schema/numeric/sensitive/categorical/identifier validation: PASSED")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m src.data_loader <command>``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.data_loader",
        description="UCI Adult Income acquisition, integrity validation and duplicate reporting (S04.3).",
    )
    parser.add_argument("command", choices=("acquire", "validate", "report"),
                        help="acquire=download and extract; validate=check only; report=write quality report")
    parser.add_argument("--root", default=None, help="repository root (defaults to the project root)")
    parser.add_argument("--archive", default=None, help="existing local adult.zip to reuse")
    parser.add_argument(
        "--replace-raw",
        action="store_true",
        help=(
            "explicitly approve overwriting existing raw files whose bytes differ "
            "from the archive; without this flag differing files abort acquisition"
        ),
    )
    args = parser.parse_args(argv)

    root = resolve_root(args.root)
    try:
        if args.command == "acquire":
            manifest = acquire_dataset(
                root, archive=args.archive, replace_raw=bool(args.replace_raw)
            )
            counts = manifest["record_counts"]
            print(f"archive sha256 : {manifest['archive']['sha256']}")
            print(f"adult.data     : {counts['adult.data']} records")
            print(f"adult.test     : {counts['adult.test']} records")
            print(f"combined       : {counts['combined']} records")
            for name, meta in manifest["files"].items():
                print(f"  {name:<12}: {meta['bytes']} bytes sha256={meta['sha256']}")
            reuse = manifest["extraction"]
            print("reused files   :", reuse["members_reused"])
            print("modified files :", reuse["raw_files_modified"])
            print("manifest       :", root / load_config(root)["paths"]["data_manifest"])
        elif args.command == "validate":
            _, info = prepare_dataset(root=root)
            _print_summary(info)
        else:
            path, report = write_quality_report(root)
            _print_summary(
                {
                    "raw_records": report["dataset"]["raw_records"],
                    "cleaned_records": report["dataset"]["cleaned_records"],
                    "files": report["dataset"]["files"],
                    "target": report["validation"]["target"],
                    "sensitive": report["validation"]["sensitive_attributes"],
                    "predictors": report["predictor_policy"]["model_predictors"],
                }
            )
            dup = report["duplicates"]
            print(f"full-record duplicates      : {dup['full_record_duplicates']['duplicate_row_count']}")
            print(f"predictor-profile duplicates: {dup['predictor_profile_duplicates']['duplicate_row_count']}")
            print(f"conflicting-label groups    : {dup['conflicting_labels']['conflicting_group_count']}")
            overlap = dup["source_overlap_predictor_profile"]
            print(f"source profile overlap      : {overlap['profiles_present_in_both_files']}")
            print(f"observations preserved      : {report['dataset']['records_preserved']}")
            print(f"quality report : {path}")
        return 0
    except DataValidationError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 1
    except AcquisitionError as exc:
        print(f"ACQUISITION ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
