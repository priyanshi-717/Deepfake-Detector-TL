"""Load a local benchmark manifest and validate its video paths."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
from typing import Literal, cast

Label = Literal["Real", "Fake"]

_REQUIRED_FIELDS = {"sample_id", "video_path", "label", "dataset", "split"}
_OPTIONAL_FIELDS = {"source_group", "manipulation"}
_WINDOWS_FORBIDDEN = set('<>:"\\|?*')


class ManifestError(ValueError):
    """The manifest or dataset root is invalid."""


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    video_path: str
    label: Label
    dataset: str
    split: str
    source_group: str | None
    manipulation: str | None


@dataclass(frozen=True)
class BenchmarkManifest:
    filename: str
    sha256: str
    dataset_root: Path
    samples: tuple[BenchmarkSample, ...]


def resolve_video_path(root: Path, relative: str) -> Path:
    """Resolve a portable relative path under the validated dataset root."""
    parts = relative.split("/")
    if any(
        part in {"", ".", ".."}
        or part.endswith((" ", "."))
        or PureWindowsPath(part).is_reserved()
        or any(char in _WINDOWS_FORBIDDEN or ord(char) < 32 for char in part)
        for part in parts
    ):
        raise ManifestError(f"Unsafe relative video path: {relative!r}")
    try:
        path = root.joinpath(*parts).resolve()
    except (OSError, RuntimeError) as exc:
        raise ManifestError(f"Cannot resolve video path: {relative!r}") from exc
    if path == root or not path.is_relative_to(root):
        raise ManifestError(f"Video path escapes dataset root: {relative!r}")
    return path


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _text(value: object, field: str) -> str:
    if (
        not isinstance(value, str) or not value or value != value.strip()
        or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value)
    ):
        raise ManifestError(f"{field} must be a nonempty string without padding or control characters")
    return value


def load_manifest(manifest_path: Path, dataset_root: Path) -> BenchmarkManifest:
    """Read a nonempty UTF-8 JSON array in its declared evaluation order."""
    root = dataset_root.resolve()
    if not root.is_dir():
        raise ManifestError("Dataset root must be an existing directory")
    raw = manifest_path.read_bytes()
    try:
        entries = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Invalid UTF-8 JSON manifest: {manifest_path.name}") from exc
    if not isinstance(entries, list) or not entries:
        raise ManifestError("Manifest must be a nonempty JSON array")

    samples = []
    ids = set()
    relative_paths = set()
    resolved_paths = set()
    for index, entry in enumerate(entries, start=1):
        try:
            if (
                not isinstance(entry, dict) or not _REQUIRED_FIELDS <= entry.keys()
                or entry.keys() - (_REQUIRED_FIELDS | _OPTIONAL_FIELDS)
            ):
                raise ManifestError("Entry has missing required fields or unknown fields")
            required = {field: _text(entry[field], field) for field in sorted(_REQUIRED_FIELDS)}
            if required["label"] not in {"Real", "Fake"}:
                raise ManifestError("label must be Real or Fake")
            sample_id = required["sample_id"]
            if sample_id in ids:
                raise ManifestError(f"Duplicate sample ID: {sample_id!r}")
            relative = required["video_path"]
            resolved = resolve_video_path(root, relative).relative_to(root).as_posix().casefold()
            if relative.casefold() in relative_paths or resolved in resolved_paths:
                raise ManifestError(f"Duplicate video path: {relative!r}")
            optional = {
                field: _text(value, field) if (value := entry.get(field)) is not None else None
                for field in sorted(_OPTIONAL_FIELDS)
            }
            samples.append(BenchmarkSample(
                sample_id, relative, cast(Label, required["label"]),
                required["dataset"], required["split"], optional["source_group"],
                optional["manipulation"],
            ))
            ids.add(sample_id)
            relative_paths.add(relative.casefold())
            resolved_paths.add(resolved)
        except ManifestError as exc:
            raise ManifestError(f"Manifest entry {index}: {exc}") from exc

    return BenchmarkManifest(manifest_path.name, hashlib.sha256(raw).hexdigest(), root, tuple(samples))
