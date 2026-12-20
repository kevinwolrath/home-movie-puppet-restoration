"""Minimal project client driver integrating with the external cloud-gpu-controller HTTP API (REQ-09, REQ-10).

Talks exclusively to the controller's public project-scoped HTTP endpoints using an agent
bearer token. Holds zero provider credentials, zero admin privileges, and never bypasses
controller budget/policy guards.
"""

from __future__ import annotations

import hashlib
import json
import socket
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

PINNED_PYTORCH_A40_IMAGE = (
    "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
    "@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755"
)


class CloudDriverError(RuntimeError):
    pass


class BudgetLimitExceededError(CloudDriverError):
    """Raised before provisioning when the controller estimate exceeds the approved budget (REQ-09)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_a40_restoration_job_spec(
    *,
    job_name: str,
    project: str,
    gpu_type: str,
    max_hourly_rate_usd: str,
    max_total_usd: str,
    max_runtime_minutes: int,
    bundle_path: Path,
    worker_path: Path,
    command: list[str],
    image: str = PINNED_PYTORCH_A40_IMAGE,
    container_disk_gb: int = 25,
    max_output_mb: int = 120,
    startup_timeout_minutes: int | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a schema_version 1 cloud-gpu-controller JobSpec with verified SHA-256 input hashes."""
    return {
        "schema_version": 1,
        "name": job_name,
        "project": project,
        "image": image,
        "command": list(command),
        "resources": {
            "gpu_type": gpu_type,
            "gpu_count": 1,
            "container_disk_gb": int(container_disk_gb),
            "temp_volume_gb": 0,
        },
        "limits": {
            "max_runtime_minutes": int(max_runtime_minutes),
            "max_total_usd": str(max_total_usd),
            "max_hourly_rate_usd": str(max_hourly_rate_usd),
            "startup_timeout_minutes": int(startup_timeout_minutes or min(10, max_runtime_minutes)),
            "max_output_mb": int(max_output_mb),
        },
        "inputs": [
            {
                "path": "cloud_a40_worker.py",
                "sha256": _sha256_file(worker_path),
                "size_bytes": worker_path.stat().st_size,
            },
            {
                "path": "work_bundle.tar",
                "sha256": _sha256_file(bundle_path),
                "size_bytes": bundle_path.stat().st_size,
            },
        ],
        "outputs": [
            {"path": "restored_frames.tar", "required": True},
            {"path": "gpu_execution_report.json", "required": True},
        ],
        "checkpoints": None,
        "model_cache": {"download_gb": "0.05", "persistent": False},
        "storage": {"persistent": False},
        "env": dict(env or {}),
    }


class CloudJobDriver:
    """Thin stdlib HTTP client for submitting, monitoring, and retrieving jobs via cloud-gpu-controller."""

    def __init__(self, *, server_url: str, token: str, timeout: float = 60.0) -> None:
        self.server_url = server_url.rstrip("/")
        self._token = token
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        raw_body: bool = False,
        raw_response: bool = False,
    ) -> Any:
        headers = {"Authorization": f"Bearer {self._token}"}
        data: bytes | None = None
        if raw_body:
            data = body
            headers["Content-Type"] = "application/octet-stream"
        elif body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.server_url + path, data=data, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                payload = resp.read()
                return payload if raw_response else json.loads(payload.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            raise CloudDriverError(f"controller {method} {path} returned HTTP {exc.code}: {detail}") from None
        except OSError as exc:
            raise CloudDriverError(f"controller {method} {path} network error: {exc}") from None

    def estimate(self, spec: dict[str, Any]) -> dict[str, Any]:
        return dict(self._request("POST", "/v1/estimate", {"spec": spec}))

    def submit(self, spec: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        return dict(self._request("POST", "/v1/jobs", {"spec": spec, "idempotency_key": idempotency_key}))

    def upload_input(self, job_id: str, rel_path: str, file_path: Path) -> dict[str, Any]:
        return dict(
            self._request(
                "PUT",
                f"/v1/jobs/{job_id}/inputs?path={quote(rel_path)}",
                file_path.read_bytes(),
                raw_body=True,
                raw_response=False,
            )
        )

    def status(self, job_id: str) -> dict[str, Any]:
        return dict(self._request("GET", f"/v1/jobs/{job_id}"))

    def manifest(self, job_id: str) -> dict[str, Any]:
        return dict(self._request("GET", f"/v1/jobs/{job_id}/manifest"))

    def fetch_output(self, job_id: str, rel_path: str) -> bytes:
        return bytes(self._request("GET", f"/v1/jobs/{job_id}/outputs?path={quote(rel_path)}", raw_response=True))

    def submit_and_run(
        self,
        *,
        spec: dict[str, Any],
        input_files: dict[str, Path],
        output_dir: Path,
        approved_budget_usd: str,
        idempotency_key: str,
        terminal_states: tuple[str, ...] = ("RECONCILED",),
        poll_interval_seconds: float = 2.0,
        timeout_seconds: float = 1200.0,
    ) -> dict[str, Any]:
        """Estimate -> enforce REQ-09 budget gate -> submit -> upload -> monitor -> hash-verified fetch."""
        est = self.estimate(spec)
        est_total = Decimal(str(est["total_usd"]))
        cap = Decimal(str(approved_budget_usd))
        if est_total > cap:
            raise BudgetLimitExceededError(
                f"Estimated reservation ${est_total} exceeds approved budget ceiling ${cap}; refusing before provisioning (REQ-09)."
            )

        job = self.submit(spec, idempotency_key=idempotency_key)
        job_id = str(job["job_id"])
        for rel_path, local_path in input_files.items():
            self.upload_input(job_id, rel_path, local_path)

        deadline = time.monotonic() + timeout_seconds
        current = job
        while True:
            current = self.status(job_id)
            if current["state"] in terminal_states or current["state"] == "REJECTED":
                break
            if time.monotonic() >= deadline:
                raise CloudDriverError(f"Timed out waiting for job {job_id} (state={current['state']})")
            time.sleep(poll_interval_seconds)

        mf = self.manifest(job_id)
        fetched: list[str] = []
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        for item in mf.get("outputs", []):
            raw = self.fetch_output(job_id, item["path"])
            if len(raw) != int(item["size"]) or hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise CloudDriverError(f"Output hash mismatch for {item['path']}")
            dest = out_root / item["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            fetched.append(str(dest))

        return {
            "job_id": job_id,
            "state": current["state"],
            "outcome": current["outcome"],
            "exit_code": current.get("exit_code"),
            "charged_usd": current.get("charged_usd"),
            "estimate": est,
            "manifest": mf,
            "fetched_files": fetched,
        }


@dataclass
class SimulatedControllerHandle:
    url: str
    agent_token: str
    sim_db_path: Path
    controller_db_path: Path

    def active_resources(self) -> list[dict[str, Any]]:
        """Query simulator state DB directly to verify zero residual billable resources (REQ-10)."""
        if not self.sim_db_path.is_file():
            return []
        conn = sqlite3.connect(str(self.sim_db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT provider_id, kind, name, status FROM sim_resources WHERE status != 'terminated'"
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def start_simulated_controller(
    *,
    cgc_root: Path,
    cgc_python: Path,
    work_dir: Path,
    project: str = "dark-crystal",
    budget_usd: str = "1.00",
    max_hourly_rate_usd: str = "0.75",
) -> Iterator[SimulatedControllerHandle]:
    """Launch the real cloud-gpu-controller against its offline simulator for REQ-09/REQ-10 testing."""
    wd = Path(work_dir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    port = _free_port()

    policy = {
        "schema_version": 1,
        "limits": {
            "max_hourly_rate_usd": max_hourly_rate_usd,
            "max_runtime_minutes": 15,
            "max_gpus_per_job": 1,
            "max_concurrent_gpus": 1,
        },
        "budgets": {"global_usd": budget_usd, "projects": {project: budget_usd}},
        "pricing": {"max_price_age_seconds": 900, "max_storage_rate_age_seconds": 7776000},
        "overhead": {
            "provisioning_minutes": 5,
            "teardown_minutes": 2,
            "container_start_minutes": 2,
            "model_download_mbps": 200,
            "transfer_mbps": 50,
            "default_output_mb": 10,
            "safety_margin_percent": 20,
        },
        "storage": {"allow_persistent_storage": False, "allow_persistent_model_cache": False},
        "live_mode_enabled": False,
    }
    (wd / "policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")

    config = {
        "schema_version": 1,
        "install_id": "dcsim01",
        "database": "controller.db",
        "policy": "policy.json",
        "artifacts_dir": "artifacts",
        "provider": {
            "kind": "simulator",
            "simulator": {
                "state": "sim.db",
                "seed": 42,
                "boot_seconds": 5,
                "billing_delay_seconds": 5,
                "consistency_seconds": 2,
                "default_workload_seconds": 5,
                "time_scale": 120,
            },
        },
        "scheduler": {"poll_seconds": 0.2, "max_create_attempts": 1},
        "service": {"host": "127.0.0.1", "port": port},
        "alerts": {"file": "alerts.jsonl"},
    }
    cfg_path = wd / "admin-config.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    tok_proc = subprocess.run(
        [
            str(cgc_python), "-m", "cloud_gpu_controller", "admin", "token-create",
            "--config", str(cfg_path), "--name", "dc-agent", "--role", "agent", "--project", project,
        ],
        cwd=cgc_root, capture_output=True, text=True, check=True, timeout=30,
    )
    agent_token = tok_proc.stdout.strip()

    proc = subprocess.Popen(
        [str(cgc_python), "-m", "cloud_gpu_controller", "serve", "--config", str(cfg_path)],
        cwd=cgc_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        # Wait for /v1/health
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready = False
        for _ in range(100):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Simulated controller exited early: {out}")
            try:
                with opener.open(url + "/v1/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except OSError:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Simulated controller did not become healthy in time")
        yield SimulatedControllerHandle(
            url=url, agent_token=agent_token, sim_db_path=wd / "sim.db", controller_db_path=wd / "controller.db"
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
