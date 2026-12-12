"""Internet Archive workprint checksum validation and provenance registration."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any

from puppet_restore.media import compute_sha256, probe_media, probe_to_dict


def _compute_archive_hashes(path: Path, chunk_size: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Stream-compute MD5, SHA-1, SHA-256, CRC32, and byte size in a single read-only pass."""
    md5 = hashlib.md5()
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    crc = 0
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
            crc = zlib.crc32(chunk, crc)
            total_bytes += len(chunk)
    return {
        "size": total_bytes,
        "md5": md5.hexdigest(),
        "sha1": sha1.hexdigest(),
        "sha256": sha256.hexdigest(),
        "crc32": f"{crc & 0xFFFFFFFF:08x}",
    }


def _find_xml_file(archive_dir: Path, suffix: str) -> Path:
    matches = sorted(archive_dir.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"No '*{suffix}' metadata file found in {archive_dir}")
    return matches[0]


def validate_archive_workprint(
    *,
    archive_dir: Path,
    video_filename: str,
    archive_url: str,
) -> dict[str, Any]:
    """Validate a downloaded Internet Archive workprint MP4 against _files.xml and _meta.xml."""
    resolved_dir = archive_dir.resolve()
    video_path = (resolved_dir / video_filename).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Archive video file not found: {video_path}")

    files_xml_path = _find_xml_file(resolved_dir, "_files.xml")
    meta_xml_path = _find_xml_file(resolved_dir, "_meta.xml")

    files_root = ET.parse(files_xml_path).getroot()
    expected: dict[str, str] | None = None
    for f_elem in files_root.findall("file"):
        if f_elem.attrib.get("name") == video_filename:
            expected = {
                "source_attr": f_elem.attrib.get("source", ""),
                **{child.tag: (child.text or "").strip() for child in f_elem},
            }
            break
    if expected is None:
        raise ValueError(f"Entry '{video_filename}' not found in {files_xml_path}")

    meta_root = ET.parse(meta_xml_path).getroot()
    metadata: dict[str, str] = {}
    for child in meta_root:
        if child.tag in {
            "identifier",
            "title",
            "mediatype",
            "publicdate",
            "addeddate",
            "uploader",
            "creator",
            "date",
            "runtime",
        }:
            metadata[child.tag] = (child.text or "").strip()

    actual = _compute_archive_hashes(video_path)
    checks = {
        "size_match": str(actual["size"]) == expected.get("size", ""),
        "md5_match": actual["md5"].lower() == expected.get("md5", "").lower(),
        "sha1_match": actual["sha1"].lower() == expected.get("sha1", "").lower(),
        "crc32_match": actual["crc32"].lower() == expected.get("crc32", "").lower(),
    }
    checksums_valid = all(checks.values())
    probe = probe_media(video_path)

    return {
        "video_path": str(video_path),
        "video_filename": video_filename,
        "archive_url": archive_url,
        "files_xml_path": str(files_xml_path.resolve()),
        "files_xml_sha256": compute_sha256(files_xml_path),
        "meta_xml_path": str(meta_xml_path.resolve()),
        "meta_xml_sha256": compute_sha256(meta_xml_path),
        "expected_checksums": {
            "size": expected.get("size"),
            "md5": expected.get("md5"),
            "sha1": expected.get("sha1"),
            "crc32": expected.get("crc32"),
        },
        "actual_checksums": actual,
        "checks": checks,
        "checksums_valid": checksums_valid,
        "metadata": metadata,
        "probe": probe_to_dict(probe),
        "provenance": {
            "source_role": "primary_editorial_workprint",
            "provenance_status": "archive_verified" if checksums_valid else "checksum_mismatch",
            "archive_url": archive_url,
            "archive_identifier": metadata.get("identifier", ""),
            "editorial_authority": True,
        },
    }
