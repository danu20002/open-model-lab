"""Local-first bounded job runner. SQLite coordinates one trusted host, not WAN workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
ROLES = {"desktop-gpu": {"train-gpu", "benchmark-5m", "test", "prepare"}, "laptop-cpu": {"test", "prepare", "train-smoke"},
         "oci-coordinator": {"test"}, "cloud-gpu": {"train-gpu", "benchmark-5m", "test", "prepare"}}
MAX_SECONDS = {"test": 120, "prepare": 900, "train-smoke": 300, "train-gpu": 3600, "benchmark-5m": 900}
DB = ROOT / ".lab" / "jobs.sqlite3"
BENCHMARK_FLAGS = ["--dim", "256", "--layers", "6", "--heads", "8",
                   "--context", "512", "--batch-size", "2"]


def training_job(kind):
    return kind in {"train-smoke", "train-gpu", "benchmark-5m"}


def valid_steps(kind, steps):
    return type(steps) is int and 1 <= steps <= {
        "train-smoke": 20, "train-gpu": 1000, "benchmark-5m": 20}.get(kind, 1)


def training_command(kind, steps, run):
    if not training_job(kind) or not valid_steps(kind, steps):
        raise ValueError("Invalid training job or step limit")
    cmd = [sys.executable, str(ROOT / "train_gpt.py"), "--run-dir", str(run),
           "--steps", str(steps), "--device", "cpu" if kind == "train-smoke" else "cuda",
           "--save-every", "20"]
    return cmd + (BENCHMARK_FLAGS if kind == "benchmark-5m" else
                  ["--batch-size", "2" if kind == "train-smoke" else "8"])



def connect():
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB, isolation_level=None, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, role TEXT NOT NULL, steps INTEGER NOT NULL,
        status TEXT NOT NULL, worker TEXT, heartbeat REAL, created REAL NOT NULL,
        result TEXT)""")
    return db


def enqueue(db, kind, role, steps):
    if role not in ROLES or kind not in ROLES[role]:
        raise ValueError("Role does not allow that kind of job")
    if not valid_steps(kind, steps):
        raise ValueError("Job step limit exceeded")
    job_id = uuid.uuid4().hex
    db.execute("INSERT INTO jobs (id,kind,role,steps,status,created) VALUES (?,?,?,?,?,?)",
               (job_id, kind, role, steps, "queued", time.time()))
    print(job_id)
    return job_id


def claim(db, role, worker):
    # Serialize transactions; never auto-reclaim a stale lease. A crashed
    # process may still own the trainer lock. Manual recovery checks first.
    db.execute("BEGIN IMMEDIATE")
    try:
        row = db.execute("SELECT * FROM jobs WHERE status='queued' AND role=? ORDER BY created LIMIT 1", (role,)).fetchone()
        if row:
            db.execute("UPDATE jobs SET status='running',worker=?,heartbeat=? WHERE id=?",
                       (worker, time.time(), row["id"]))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return row


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_artifact(checkpoint, job_id, run):
    # Only own checkpoints; the trainer itself already validated its dataset.
    from train_gpt import checkpoint_read
    from prepare_data import load
    state = checkpoint_read(checkpoint)
    if not isinstance(state.get("step"), int) or state["step"] < 1:
        raise ValueError("Invalid checkpoint training step")
    load(state["dataset_id"])
    digest = file_sha(checkpoint)
    store = ROOT / ".lab" / "artifacts" / digest
    store.mkdir(parents=True, exist_ok=True)
    target = store / "latest.pt"
    tmp = store / (job_id + ".tmp")
    shutil.copyfile(checkpoint, tmp)
    if file_sha(tmp) != digest:
        raise ValueError("Checkpoint copy failed integrity check")
    os.replace(tmp, target)
    meta = {"job": job_id, "run": run.name, "step": state["step"],
            "dataset_id": state["dataset_id"], "sha256": digest,
            "config": state["config"], "bytes": target.stat().st_size}
    tmp = store / (job_id + ".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, store / "manifest.json")
    return digest


def work(db, role, worker):
    row = claim(db, role, worker)
    if not row:
        print("No queued jobs for this role.")
        return
    job_id, kind = row["id"], row["kind"]
    result, status = "", "failed"
    log_dir = ROOT / ".lab" / "logs"
    log_dir.mkdir(exist_ok=True)
    run = ROOT / ".lab" / "runs" / job_id
    if kind == "test":
        cmd = [sys.executable, str(ROOT / "test_model.py")]
    elif kind == "prepare":
        cmd = [sys.executable, str(ROOT / "prepare_data.py")]
    elif training_job(kind):
        cmd = training_command(kind, row["steps"], run)
    else:
        raise ValueError("Unexpected job kind")
    try:
        with (log_dir / (job_id + ".log")).open("wb") as log:
            with subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, shell=False) as proc:
                deadline = time.monotonic() + MAX_SECONDS[kind]
                try:
                    while proc.poll() is None:
                        db.execute("UPDATE jobs SET heartbeat=? WHERE id=?", (time.time(), job_id))
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Job exceeded its runtime limit")
                        time.sleep(1)
                except BaseException:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise
                if proc.returncode != 0:
                    raise RuntimeError(f"Job subprocess exited {proc.returncode}")
        if training_job(kind):
            result = "Checkpoint sha256: " + save_artifact(run / "latest.pt", job_id, run)
        else:
            result = "Completed; see local log."
        status = "complete"
    except Exception as exc:
        result = str(exc)
    finally:
        db.execute("UPDATE jobs SET status=?,result=?,heartbeat=? WHERE id=?", (status, result, time.time(), job_id))
        print(f"{job_id}: {status}: {result}")
    if status != "complete":
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("enqueue")
    q.add_argument("kind", choices=MAX_SECONDS)
    q.add_argument("--role", required=True, choices=ROLES)
    q.add_argument("--steps", type=int, default=1)
    w = sub.add_parser("work")
    w.add_argument("--role", required=True, choices=ROLES)
    w.add_argument("--worker", default="local")
    sub.add_parser("status")
    a = p.parse_args()
    with connect() as db:
        if a.command == "enqueue":
            enqueue(db, a.kind, a.role, a.steps)
        elif a.command == "work":
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", a.worker):
                p.error("Use a short alphanumeric worker label")
            work(db, a.role, a.worker)
        else:
            for row in db.execute("SELECT * FROM jobs ORDER BY created"):
                item = dict(row)
                item["lease_stale"] = item["status"] == "running" and time.time() - item["heartbeat"] > 30
                print(json.dumps(item))


if __name__ == "__main__":
    main()
