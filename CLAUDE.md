# Claude Code operating contract

You are implementing **Kevin's Home Puppet Theatre**, a generic, non-destructive video workprint reconstruction toolkit. See README.md and docs/architecture.md.

## Objective
Given a higher-quality master and a lower-quality earlier edit/workprint, preserve the workprint's shot order, timing and original audio while replacing only confidently matched visual ranges with master footage. Preserve unmatched and storyboard-only sequences until reviewed. This is not a generative remake.

## Execution
1. Read docs/roadmap.md, docs/architecture.md, docs/acceptance-tests.md and the next numbered task in tasks/.
2. Implement **one task at a time**. Read current repository code and tests before editing.
3. Freeze deterministic acceptance assertions **before writing production code**. Do not weaken, remove or rewrite frozen tests to make implementation pass.
4. Implement real behaviour. No TODO stand-ins, canned results, or mocking the functionality under test. Use generated synthetic video and audio test fixtures as real processing inputs.
5. Run tests and relevant CLI integration checks; preserve execution logs and requirement-to-test mapping in the active issue and run manifests.
6. Keep changes tightly scoped. Preserve existing functionality; commit meaningful checkpoints directly to main; no routine branches or PRs.
7. Resolve routine design decisions autonomously; continue unaffected tasks when possible. Report only actionable blockers.
8. On completion, provide a concise summary, test outcomes and issue link. Detailed evidence belongs in the PR, not the conversation.

## Source integrity and privacy
- Never alter original inputs; use read-only paths, explicit output directories and file hashing.
- Never commit film/media source files, generated clips, credentials or caches.
- No external API uploads by default. Future cloud jobs require explicit project opt-in and defined budget limits.
- No network needed for routine media processing. Install dependencies using normal setup procedures.
- Work on independently created fictional/synthetic fixtures until source files are provided.
- Do not conceal or misrepresent source provenance or rights. Technical components must be title-agnostic.

## System and design constraints
- Windows 11 primary developer machine, NVIDIA laptop with 8 GB VRAM, CPU-only fallback required.
- FFmpeg/FFprobe are external prerequisites. Python 3.11+, pytest and typed Python.
- All long jobs: deterministic inputs, cache keys, checkpoint/resume, clear progress, cancellation and bounded resource usage.
- Align using presentation timestamps, not assumed constant-frame-rate indices.
- Match exact footage separately from lookalike/alternative takes; ambiguous items always require approval.
- Keep manifests versioned with source hashes, time bases, confidence/evidence, overrides and provenance.
- Workprint audio is authoritative by default, including intentionally non-English dialogue.
- Never trigger AI generation in Phase 1.

## Current operating policy
Read `AGENTS.md` as the binding shared policy for all agents and all scenes, including the permanent **Source Asset Reuse and Restoration Policy** (6-step priority hierarchy: exact master substitution → photographic master asset extraction → align/warp/track/composite → conventional restoration → source-guided propagation → selective generative AI only for remaining justified deficiencies). This is film restoration, not a generative remake. Follow `TECHNIQUE.md`, `CURRENT_STATE.md`, `NEXT_TASK.md`, and the active scene restoration manifest. Phase 1 remains non-generative; later explicitly authorized experiments may run only within recorded manifest justifications and approved budgets.
