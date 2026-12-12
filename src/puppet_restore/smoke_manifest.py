"""Versioned smoke-test manifest schema for locking two 60-second ranges (Smoke 01)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from puppet_restore.media import (
    compute_sha256,
    probe_media,
    probe_to_dict,
    seconds_to_pts,
)

MANIFEST_SCHEMA_VERSION = "1.0"


@dataclass
class RangeLock:
    label: str
    start_seconds: float
    duration_seconds: float
    rationale: str
    end_seconds: float = 0.0
    start_pts: int | None = None
    end_pts: int | None = None
    time_base: str | None = None
    degradation_notes: str = ""
    interlace_check: dict[str, Any] = field(default_factory=dict)
    missing_intervals: list[dict[str, Any]] = field(default_factory=list)
    reference_frames: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.end_seconds == 0.0:
            self.end_seconds = round(self.start_seconds + self.duration_seconds, 6)


@dataclass
class SmokeManifest:
    schema_version: str
    created_at_utc: str
    project_id: str
    target_cfr: str
    total_duration_seconds: float
    sources: dict[str, dict[str, Any]]
    sequence_a: RangeLock
    sequence_b: RangeLock
    bounded_operations: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def build_smoke_manifest(
    *,
    project_id: str,
    workprint_path: Path,
    master_path: Path,
    target_cfr: str,
    sequence_a: RangeLock,
    sequence_b: RangeLock,
    bounded_operations: list[dict[str, Any]] | None = None,
    notes: list[str] | None = None,
) -> SmokeManifest:
    """Build a locked Smoke 01 manifest with SHA-256 hashes, rational timebases, and PTS."""
    wp_probe = probe_media(workprint_path)
    ms_probe = probe_media(master_path)
    if wp_probe.video is None:
        raise ValueError(f"Workprint has no video stream: {workprint_path}")

    wp_tb = wp_probe.video.time_base
    for seq in (sequence_a, sequence_b):
        seq.time_base = wp_tb
        seq.end_seconds = round(seq.start_seconds + seq.duration_seconds, 6)
        seq.start_pts = seconds_to_pts(seq.start_seconds, wp_tb)
        seq.end_pts = seconds_to_pts(seq.end_seconds, wp_tb)

    sources = {
        "workprint": {
            "path": str(workprint_path.resolve()),
            "size_bytes": wp_probe.size_bytes,
            "sha256": compute_sha256(workprint_path),
            "probe": probe_to_dict(wp_probe),
        },
        "master": {
            "path": str(master_path.resolve()),
            "size_bytes": ms_probe.size_bytes,
            "sha256": compute_sha256(master_path),
            "probe": probe_to_dict(ms_probe),
        },
    }

    return SmokeManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        created_at_utc=datetime.now(UTC).isoformat(),
        project_id=project_id,
        target_cfr=target_cfr,
        total_duration_seconds=round(sequence_a.duration_seconds + sequence_b.duration_seconds, 6),
        sources=sources,
        sequence_a=sequence_a,
        sequence_b=sequence_b,
        bounded_operations=bounded_operations or [],
        notes=notes or [],
    )


def save_smoke_manifest(manifest: SmokeManifest, path: Path) -> Path:
    """Write smoke manifest atomically to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_smoke_manifest(path: Path) -> SmokeManifest:
    """Load and reconstruct a SmokeManifest from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SmokeManifest(
        schema_version=raw["schema_version"],
        created_at_utc=raw["created_at_utc"],
        project_id=raw["project_id"],
        target_cfr=raw["target_cfr"],
        total_duration_seconds=float(raw["total_duration_seconds"]),
        sources=raw["sources"],
        sequence_a=RangeLock(**raw["sequence_a"]),
        sequence_b=RangeLock(**raw["sequence_b"]),
        bounded_operations=raw.get("bounded_operations", []),
        notes=raw.get("notes", []),
    )
