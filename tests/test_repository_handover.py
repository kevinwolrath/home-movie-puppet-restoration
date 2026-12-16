"""Frozen repository-handover assertions; do not weaken to pass."""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_frozen_handover_contract() -> None:
    data = json.loads((ROOT / "docs/repository-handover-frozen-acceptance.json").read_text())
    assert set(data["requirements"]) == {f"REQ-{number:02d}" for number in range(1, 11)}


def test_standard_handover_files_exist() -> None:
    for relative in ("AGENTS.md", "CURRENT_STATE.md", "TECHNIQUE.md", "NEXT_TASK.md", "checkpoints/CURRENT.json", "archive/README.md"):
        assert (ROOT / relative).is_file(), relative


def test_checkpoint_workflows_exist() -> None:
    data = json.loads((ROOT / "checkpoints/CURRENT.json").read_text())
    for relative in data["workflow_files"]:
        assert (ROOT / relative).exists(), relative


def test_archive_and_active_inputs_are_preserved() -> None:
    for relative in ("archive/techniques", "archive/experiments", "archive/documentation", "archive/tickets", "projects/puppet-theatre/sources", "projects/puppet-theatre/references"):
        assert (ROOT / relative).is_dir(), relative


def test_checkpoint_distinguishes_result_states() -> None:
    data = json.loads((ROOT / "checkpoints/CURRENT.json").read_text())
    assert set(data["result_categories"]) == {"approved", "provisional", "rejected", "experimental"}
    assert "CURRENT_STATE.md" in (ROOT / "AGENTS.md").read_text()


def test_cloud_gpu_assessment_contract_is_frozen() -> None:
    data = json.loads((ROOT / "docs/infrastructure/cloud-gpu-assessment-frozen-acceptance.json").read_text())
    assert set(data["requirements"]) == {f"REQ-{number:02d}" for number in range(1, 11)}


def test_cloud_gpu_assessment_covers_frozen_contract() -> None:
    text = (ROOT / "docs/infrastructure/CLOUD_GPU_ASSESSMENT.md").read_text()
    for heading in ("Current technique", "Portability", "RunPod GPU", "Financial protection", "Bounded benchmark"):
        assert heading in text
