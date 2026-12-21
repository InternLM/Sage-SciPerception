"""SciTS understanding records to `sage-training-data-v1` with the original TS encoder.

Only the data/export contract lives here.  The feature tool imports the
migrated `trainkit.ts_encoder` implementation explicitly; TrainKit never
imports an encoder at training time in features mode.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any

import numpy as np

from trainkit.dataset import SCHEMA, feature_cache, read_manifest, read_rows

TS_CONTEXT = "<TS_CONTEXT>"
RAW_SCHEMA = "sage-training-raw-v1"
FEATURE_DIM = 1024
DEFAULT_MAX_TIME_POINTS = 240000


@dataclass(frozen=True)
class ConvertedRecord:
    sample_id: str
    relative_path: str
    question: str
    answer: str
    sampling_rate: float | None
    source_index: int


@dataclass(frozen=True)
class RawSignalRecord:
    converted: ConvertedRecord
    length: int
    source_length: int
    channels: int
    output_length: int
    effective_sampling_rate: float
    source_sha256: str


def _legacy_relative_path(
    url: Any,
    time_series_root: Path | None = None,
    legacy_ts_root: str | PurePosixPath | None = None,
) -> str:
    if not isinstance(url, str) or not url:
        raise ValueError("time_series_url.url must be a non-empty string")
    path = PurePosixPath(url)
    if ".." in path.parts:
        raise ValueError(f"Unsafe legacy time-series path: {url!r}")
    if not path.is_absolute():
        if not path.parts:
            raise ValueError(f"Invalid relative time-series path: {url!r}")
        return path.as_posix()
    roots: list[PurePosixPath] = []
    if legacy_ts_root is not None:
        roots.append(PurePosixPath(legacy_ts_root))
    if time_series_root is not None:
        roots.append(PurePosixPath(Path(time_series_root).resolve().as_posix()))
    for root in roots:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if relative.is_absolute() or not relative.parts:
            raise ValueError(f"Invalid relative time-series path: {relative}")
        return relative.as_posix()
    raise ValueError(f"Absolute legacy path is outside configured roots: {url!r}")


def convert_legacy_record(
    record: Any,
    time_series_root: Path,
    source_index: int,
    *,
    legacy_ts_root: str | PurePosixPath | None = None,
) -> ConvertedRecord:
    """Convert exactly one old user/assistant understanding record."""

    if not isinstance(record, dict) or set(record) != {"id", "messages"}:
        raise ValueError("Legacy record must contain exactly id and messages")
    sample_id = record["id"]
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Legacy record id must be non-empty")
    messages = record["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Legacy record must contain one user and one assistant message")
    user, assistant = messages
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        raise ValueError("Legacy message roles must be user then assistant")
    content = user.get("content")
    if not isinstance(content, list) or len(content) != 2:
        raise ValueError("Legacy user content must contain time_series_url and text")
    ts_items = [item for item in content if isinstance(item, dict) and item.get("type") == "time_series_url"]
    text_items = [item for item in content if isinstance(item, dict) and item.get("type") == "text"]
    if len(ts_items) != 1 or len(text_items) != 1:
        raise ValueError("Legacy user content must contain exactly one signal and one text")
    ts_value = ts_items[0].get("time_series_url")
    if not isinstance(ts_value, dict) or not set(ts_value) <= {"url", "sampling_rate"}:
        raise ValueError("Invalid legacy time_series_url object")
    relative = _legacy_relative_path(
        ts_value.get("url"),
        time_series_root=time_series_root,
        legacy_ts_root=legacy_ts_root,
    )
    resolved = Path(time_series_root).resolve(strict=True) / relative
    resolved.relative_to(Path(time_series_root).resolve(strict=True))
    if not resolved.is_file():
        raise FileNotFoundError(f"Migrated time-series input does not exist: {resolved}")
    question = text_items[0].get("text")
    answer = assistant.get("content")
    if not isinstance(question, str) or question.count(TS_CONTEXT) != 1:
        raise ValueError(f"Legacy question must contain exactly one {TS_CONTEXT}")
    question = re.sub(r"[ \t]+", " ", question.replace(TS_CONTEXT, "")).strip()
    if not question or not isinstance(answer, str) or not answer.strip():
        raise ValueError("Question and answer must be non-empty text")
    rate = ts_value.get("sampling_rate")
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0):
        raise ValueError("sampling_rate must be positive when provided")
    return ConvertedRecord(
        sample_id=sample_id,
        relative_path=relative,
        question=question,
        answer=answer,
        sampling_rate=float(rate) if rate is not None else None,
        source_index=source_index,
    )


def select_legacy_records(
    path: Path,
    time_series_root: Path,
    count: int,
    *,
    legacy_ts_root: str | PurePosixPath | None = None,
) -> list[ConvertedRecord]:
    """Select evenly spaced records by source row, without guessing file length."""

    if count <= 0:
        raise ValueError("count must be positive")
    total = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank lines are not allowed")
            json.loads(line)
            total += 1
    if total == 0 or count > total:
        raise ValueError(f"Cannot select {count} records from {total} rows")
    selected = set(np.linspace(0, total - 1, count, dtype=np.int64).tolist())
    if len(selected) != count:
        raise ValueError("Selection produced duplicate source rows")
    converted: list[ConvertedRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index in selected:
                converted.append(
                    convert_legacy_record(
                        json.loads(line),
                        time_series_root,
                        source_index,
                        legacy_ts_root=legacy_ts_root,
                    )
                )
    return converted


def sage_row(record: ConvertedRecord, array_index: int) -> dict[str, Any]:
    return {
        "array_index": [array_index],
        "question": record.question,
        "answer": record.answer,
        "source_id": record.sample_id,
        "source_path": record.relative_path,
        "source_index": record.source_index,
    }


def _json_write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def raw_row(record: RawSignalRecord) -> dict[str, Any]:
    """One pure-raw row; intentionally no array_index or cached-feature reference."""
    if (
        record.length <= 0
        or record.source_length < record.length
        or record.channels <= 0
        or record.output_length <= 0
        or not np.isfinite(record.effective_sampling_rate)
        or record.effective_sampling_rate <= 0
        or re.fullmatch(r"[0-9a-f]{64}", record.source_sha256) is None
    ):
        raise ValueError(f"Invalid raw signal metadata for {record.converted.sample_id}")
    return {
        "question": record.converted.question,
        "answer": record.converted.answer,
        "source_id": record.converted.sample_id,
        "source_path": record.converted.relative_path,
        "source_index": record.converted.source_index,
        "sampling_rate": record.effective_sampling_rate,
        "raw_length": record.length,
        "source_raw_length": record.source_length,
        "channels": record.channels,
        "num_encoder_states": record.output_length,
        "source_sha256": record.source_sha256,
    }


def read_raw_manifest(manifest: Path) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if spec.get("schema") != RAW_SCHEMA:
        raise ValueError(f"{manifest} is not a {RAW_SCHEMA} manifest")
    if "features" in spec:
        raise ValueError("a pure raw run must not reference cached features")
    return spec


def raw_split_files(manifest: Path, split: str) -> list[Path]:
    spec = read_raw_manifest(manifest)
    return [Path(manifest).parent / name for name in spec["splits"][split]]


def raw_signal_path(manifest: Path, row: dict[str, Any]) -> Path:
    """Resolve one raw row beneath the manifest's fixed root, rejecting traversal."""
    spec = read_raw_manifest(manifest)
    relative = PurePosixPath(row["source_path"])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe raw source_path: {row['source_path']!r}")
    root = Path(spec["time_series_root"]).resolve(strict=True)
    resolved = (root / Path(relative.as_posix())).resolve(strict=True)
    resolved.relative_to(root)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def write_raw_export(
    output: Path,
    records_by_file: list[tuple[Path, list[RawSignalRecord]]],
    *,
    time_series_root: Path,
    encoder_package: Path,
    generator: dict[str, Any],
    max_time_points: int = DEFAULT_MAX_TIME_POINTS,
) -> dict[str, Any]:
    """Atomically write a pure-raw export bound to the initial encoder package."""
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(f"Refusing to overwrite existing raw export: {output}")
    if not any(group for _, group in records_by_file):
        raise ValueError("Cannot create an empty raw export")
    encoder_manifest = json.loads((Path(encoder_package) / "manifest.json").read_text(encoding="utf-8"))
    if encoder_manifest.get("format") != "ts-sft-encoder-v1":
        raise ValueError("Unexpected original encoder package format")
    object_count = sum(len(group) for _, group in records_by_file)
    # Hash rows incrementally so a full SciTS export does not retain a second list of millions of dicts.
    revision = hashlib.sha256(b"sage-training-raw-v1\0")
    revision.update(encoder_manifest["source"]["sha256"].encode("ascii"))
    revision.update(encoder_manifest["artifacts"]["weights_sha256"].encode("ascii"))
    for _, group in records_by_file:
        for record in group:
            revision.update(
                json.dumps(raw_row(record), ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
            )
    revision_hash = revision.hexdigest()[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        split_names = []
        source_entries = []
        for input_path, group in records_by_file:
            split_name = f"{Path(input_path).stem}.jsonl"
            split_names.append(split_name)
            with (temporary / split_name).open("x", encoding="utf-8") as handle:
                for record in group:
                    handle.write(json.dumps(raw_row(record), ensure_ascii=False, allow_nan=False) + "\n")
            source_entries.append(
                {"path": str(Path(input_path).resolve()), "records": len(group), "split": split_name}
            )
        manifest = {
            "schema": RAW_SCHEMA,
            "dataset_id": "scits-understanding-raw",
            "modality": "time_series",
            "revision": f"scits-raw-{revision_hash}",
            "splits": {"train": split_names},
            "time_series_root": str(Path(time_series_root).resolve()),
            "sources": source_entries,
            "num_objects": object_count,
            "max_time_points": max_time_points,
            "encoder": {
                "name": "original-interns2-time-series-encoder",
                "package": str(Path(encoder_package).resolve()),
                "source_sha256": encoder_manifest["source"]["sha256"],
                "weights_sha256": encoder_manifest["artifacts"]["weights_sha256"],
            },
            "generator": generator,
        }
        _json_write(temporary / "dataset.json", manifest)
        os.chmod(temporary, 0o755)
        os.rename(temporary, output)
    except BaseException:
        if os.path.lexists(temporary):
            shutil.rmtree(temporary)
        raise
    return audit_raw_export(output)


def audit_raw_export(output: Path) -> dict[str, Any]:
    manifest_path = Path(output) / "dataset.json"
    manifest = read_raw_manifest(manifest_path)
    count = 0
    output_lengths = []
    for split in manifest["splits"]["train"]:
        for row in read_rows(output / split):
            if "array_index" in row or "pixel_values" in row:
                raise ValueError("raw export contains a cached-feature reference")
            raw_signal_path(manifest_path, row)
            raw_row(
                RawSignalRecord(
                    converted=ConvertedRecord(
                        sample_id=row["source_id"],
                        relative_path=row["source_path"],
                        question=row["question"],
                        answer=row["answer"],
                        sampling_rate=row["sampling_rate"],
                        source_index=row["source_index"],
                    ),
                    length=row["raw_length"],
                    source_length=row["source_raw_length"],
                    channels=row["channels"],
                    output_length=row["num_encoder_states"],
                    effective_sampling_rate=row["sampling_rate"],
                    source_sha256=row["source_sha256"],
                )
            )
            output_lengths.append(row["num_encoder_states"])
            count += 1
    if count != manifest["num_objects"] or not output_lengths:
        raise ValueError("raw export object count mismatch")
    return {
        "manifest": str(manifest_path),
        "revision": manifest["revision"],
        "objects": count,
        "lengths": {
            "min": min(output_lengths),
            "max": max(output_lengths),
            "mean": float(np.mean(output_lengths)),
        },
        "dtype": "float32",
        "pure_raw": True,
    }


def write_export(
    output: Path,
    records_by_file: list[tuple[Path, list[ConvertedRecord]]],
    features: Iterable[np.ndarray],
    *,
    encoder_package: Path,
    generator: dict[str, Any],
    max_time_points: int = DEFAULT_MAX_TIME_POINTS,
) -> dict[str, Any]:
    """Atomically write a complete export and audit every feature object."""

    output = Path(output)
    records = [record for _, group in records_by_file for record in group]
    feature_list = list(features)
    if len(records) != len(feature_list):
        raise ValueError(f"Feature count {len(feature_list)} != record count {len(records)}")
    if not records:
        raise ValueError("Cannot create an empty training export")
    widths = []
    for index, values in enumerate(feature_list):
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] <= 0 or array.shape[1] != FEATURE_DIM:
            raise ValueError(f"Feature {index} must have shape [N,{FEATURE_DIM}], got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"Feature {index} contains NaN/Inf")
        widths.append(array.shape[0])
    nodes = np.concatenate(feature_list).astype(np.float32, copy=False)
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64))).astype(np.int64)
    encoder_manifest_path = Path(encoder_package) / "manifest.json"
    encoder_manifest = json.loads(encoder_manifest_path.read_text(encoding="utf-8"))
    if encoder_manifest.get("format") != "ts-sft-encoder-v1":
        raise ValueError("Unexpected original encoder package format")
    row_payload = [
        sage_row(record, index) for index, record in enumerate(records)
    ]
    revision_hash = hashlib.sha256(
        json.dumps(
            {
                "rows": row_payload,
                "nodes_sha256": hashlib.sha256(nodes.tobytes()).hexdigest(),
                "encoder": encoder_manifest["source"]["sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    revision = f"scits-understanding-{revision_hash}"

    output.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(f"Refusing to overwrite existing export: {output}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        (temporary / "features").mkdir()
        np.save(temporary / "features" / "nodes.npy", nodes, allow_pickle=False)
        np.save(temporary / "features" / "offsets.npy", offsets, allow_pickle=False)
        feature_spec = {
            "feature_dim": FEATURE_DIM,
            "nodes": "nodes.npy",
            "offsets": "offsets.npy",
            "dtype": "float32",
            "objects": len(records),
            "rows": int(nodes.shape[0]),
            "max_rows_per_object": max(widths),
            "encoder": {
                "name": "original-interns2-time-series-encoder",
                "package": str(Path(encoder_package).resolve()),
                "package_format": encoder_manifest["format"],
                "length_version": encoder_manifest["length_version"],
                "source_sha256": encoder_manifest["source"]["sha256"],
                "weights_sha256": encoder_manifest["artifacts"]["weights_sha256"],
            },
            "generator": generator,
            "preprocessing": {
                "loader_normalization": False,
                "encoder_internal_normalization": True,
                "max_time_points": max_time_points,
                "truncation": "prefix-before-encoder",
            },
            "transport_dtype": "float32",
        }
        _json_write(temporary / "features" / "features.json", feature_spec)
        offset = 0
        split_names = []
        source_entries = []
        for input_path, group in records_by_file:
            split_name = f"{Path(input_path).stem}.jsonl"
            split_names.append(split_name)
            rows = [sage_row(record, offset + index) for index, record in enumerate(group)]
            with (temporary / split_name).open("x", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            offset += len(group)
            source_entries.append({"path": str(Path(input_path).resolve()), "records": len(group), "split": split_name})
        manifest = {
            "schema": SCHEMA,
            "dataset_id": "scits-understanding",
            "modality": "time_series",
            "revision": revision,
            "features": "features/features.json",
            "splits": {"train": split_names},
            "time_series_root": str(Path(generator["time_series_root"]).resolve()),
            "sources": source_entries,
            "num_objects": len(records),
        }
        _json_write(temporary / "dataset.json", manifest)
        os.chmod(temporary, 0o755)
        os.rename(temporary, output)
    except BaseException:
        if os.path.lexists(temporary):
            shutil.rmtree(temporary)
        raise
    return audit_export(output)


def audit_export(output: Path) -> dict[str, Any]:
    """Reopen the written export and validate all objects, not just a sample."""

    manifest_path = Path(output) / "dataset.json"
    manifest = read_manifest(manifest_path)
    cache = feature_cache(manifest_path)
    offsets = cache.offsets
    nodes = cache.nodes
    if offsets.dtype != np.int64 or offsets[0] != 0:
        raise ValueError("offsets must be int64 and start at zero")
    if not np.all(offsets[1:] > offsets[:-1]):
        raise ValueError("Every feature object must be non-empty")
    if int(offsets[-1]) != nodes.shape[0] or cache.rows != manifest["num_objects"]:
        raise ValueError("offsets do not cover exactly the objects and nodes")
    lengths = np.diff(offsets)
    if cache.feature_dim != FEATURE_DIM:
        raise ValueError(f"Unexpected SciTS feature_dim: {cache.feature_dim}")
    if nodes.dtype != np.float32 or not np.isfinite(nodes).all():
        raise ValueError("nodes must be finite float32")
    referenced = 0
    for split in manifest["splits"]["train"]:
        for row in (output / split).read_text(encoding="utf-8").splitlines():
            item = json.loads(row)
            if set(item["array_index"]) != {referenced}:
                raise ValueError("array_index must reference every exported object exactly once in order")
            if not item["question"] or not item["answer"]:
                raise ValueError("Empty question/answer in training export")
            referenced += 1
    if referenced != cache.rows:
        raise ValueError("Not every exported feature object is referenced by training rows")
    return {
        "manifest": str(manifest_path),
        "revision": manifest["revision"],
        "objects": cache.rows,
        "feature_dim": cache.feature_dim,
        "rows": int(nodes.shape[0]),
        "lengths": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
        },
        "dtype": str(nodes.dtype),
        "transport_dtype": "float32",
        "all_finite": True,
    }
