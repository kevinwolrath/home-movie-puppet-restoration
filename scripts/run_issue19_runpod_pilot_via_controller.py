"""Submit, monitor, and retrieve the owner-approved Issue #19 RunPod A40 Wan2.1-VACE pilot
strictly through `cloud-gpu-controller`'s public HTTP API (never holding RunPod credentials).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puppet_restore.cloud_gpu_driver import CloudJobDriver

PILOT_BUNDLE_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_reconstruction/pilot_bundle"
PILOT_OUT_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_reconstruction/pilot_outputs"
DEFAULT_JOB_SPEC_PATH = PILOT_BUNDLE_DIR / "runpod_issue19_jen_shot2_pilot_job.json"
WORKER_PATH = ROOT / "src/puppet_restore/runpod_vace_pilot_worker.py"
TOKEN_PATH = Path(r"C:\dev-env\cloud-gpu-controller\local\live-benchmark\agent-issue19.token")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-spec", type=Path, default=DEFAULT_JOB_SPEC_PATH)
    args = parser.parse_args()

    PILOT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.job_spec.read_text(encoding="utf-8"))
    tok = TOKEN_PATH.read_text(encoding="utf-8").strip()

    driver = CloudJobDriver(server_url="http://127.0.0.1:8765", token=tok, timeout=180.0)

    est = driver.estimate(spec)
    print(f"[Pilot Runner] Controller estimate: ${est['total_usd']} (rate=${est['hourly_rate_usd']}/hr, billable={est['billable_seconds']}s)", flush=True)
    assert Decimal(str(est["total_usd"])) <= Decimal("1.00"), f"Estimate ${est['total_usd']} exceeds $1.00 job cap!"

    idem = f"{spec['name']}-{int(time.time())}"
    job = driver.submit(spec, idempotency_key=idem)
    job_id = str(job["job_id"])
    print(f"[Pilot Runner] Submitted job_id={job_id} (state={job['state']})", flush=True)
    (PILOT_OUT_DIR / "last_runpod_job_id.txt").write_text(job_id, encoding="utf-8")

    for inp in spec["inputs"]:
        rel_name = inp["path"]
        local_p = WORKER_PATH if rel_name == WORKER_PATH.name else (PILOT_BUNDLE_DIR / rel_name)
        print(f"[Pilot Runner] Uploading {rel_name} ({local_p.stat().st_size / (1024**2):.2f} MB)...", flush=True)
        driver.upload_input(job_id, rel_name, local_p)
    print("[Pilot Runner] Inputs uploaded & SHA-256 verified! Waiting for RunPod A40 execution...", flush=True)

    last_state = ""
    t0 = time.time()
    while True:
        st = driver.status(job_id)
        cur_state = f"{st['state']}/{st.get('outcome')}"
        if cur_state != last_state:
            print(f"[{time.time() - t0:6.1f}s] state={st['state']} outcome={st.get('outcome')} exit_code={st.get('exit_code')} error={st.get('error')}", flush=True)
            last_state = cur_state
        if st["state"] in ("TERMINATED", "RECONCILED", "REJECTED", "FAILED", "CANCELLED"):
            break
        time.sleep(10.0)

    print(f"\n[Pilot Runner] Terminal state reached: {json.dumps(st, indent=2)}", flush=True)
    (PILOT_OUT_DIR / "controller_job_status.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    # Fetch remote logs if endpoint exists
    try:
        logs = driver._request("GET", f"/v1/jobs/{job_id}/logs")
        (PILOT_OUT_DIR / "remote_job_logs.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
        print("[Pilot Runner] Saved remote_job_logs.json", flush=True)
    except Exception as exc:
        print(f"[Pilot Runner] Log fetch note: {exc}", flush=True)

    # Fetch all available hash-verified outputs!
    mf = driver.manifest(job_id)
    (PILOT_OUT_DIR / "controller_manifest.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
    for item in mf.get("outputs", []):
        print(f"[Pilot Runner] Fetching {item['path']} ({int(item['size']) / (1024**2):.2f} MB)...", flush=True)
        raw = driver.fetch_output(job_id, item["path"])
        assert len(raw) == int(item["size"]) and hashlib.sha256(raw).hexdigest() == item["sha256"], f"Hash mismatch on {item['path']}"
        dest = PILOT_OUT_DIR / item["path"]
        dest.write_bytes(raw)
        print(f"  -> Verified & saved {dest}", flush=True)

    tar_p = PILOT_OUT_DIR / "reconstructed_pilot.tar"
    if tar_p.exists():
        print("[Pilot Runner] Extracting reconstructed_pilot.tar...", flush=True)
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(PILOT_OUT_DIR)
        print("[Pilot Runner] Extracted all pilot frames cleanly!", flush=True)

    if st.get("outcome") != "SUCCEEDED":
        sys.exit(2)


if __name__ == "__main__":
    main()
