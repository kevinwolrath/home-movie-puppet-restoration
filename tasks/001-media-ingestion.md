# Ticket 001 — Media ingestion and source protection

## Scope
First implementation ticket. Deliver actual working media import/inspection for two source paths and persist a versioned manifest. No detection, matching, editing UI or AI generation.

## Freeze acceptance tests first
- **REQ-01:** Generate two short videos programmatically using installed FFmpeg with different codecs/resolutions/frame rates and at least one audio stream. Invoke CLI on both and assert correct per-stream fields (codec, width, height, average and real frame rates as rationals, time_base, duration/start_time where available, sample rate/channel data), tool versions and input identity. Include one variable-frame-rate or nonzero-start-time case where practical and account explicitly for unavailable metadata.
- **REQ-02:** Hash both input files before and after ingestion, assert identical SHA-256 and bytes; reject output directories that resolve to input file paths. A second run with unchanged inputs must be idempotent and reuse safe metadata.

## Implementation
Implement `puppet-restore ingest --master PATH --workprint PATH --project-dir PATH`, with clear error exit codes. Resolve input paths, ensure both are readable files and distinct, validate ffprobe presence/version, call ffprobe via safe subprocess arg arrays, calculate streamed SHA-256, write atomic JSON manifest (version, original absolute paths, bytes, hashes, ffprobe streams/format, creation timestamp, tool version) without copying/modifying media. Non-destructive location under gitignored project directory; fail safely on manifest conflict, with explicit re-import mode if needed. Include Windows path tests and a README quick start.

## Required verification
Run pytest with genuinely generated media, inspect JSON output and show input hash equality. List commands, results and diff mapped to REQ-01/02 in PR.

## Delivery
Single PR for 001. Do not start 002 until 001 is accepted.
