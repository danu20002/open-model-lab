"""Private loopback-only pull coordinator. Tunnel over trusted SSH; never publish the port."""
import argparse
from contextlib import closing
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError
import uuid

from orchestrate import ROLES, MAX_SECONDS, ROOT, save_artifact, training_job, valid_steps, training_command

RUNTIME = ROOT / ".lab" / "remote"
LEASE = 60
MAX_ARTIFACT = 128 * 1024 * 1024
MAX_JSON = 65536


def token(role):
    return os.environ.get("MODELLAB_TOKEN_" + role.upper().replace("-", "_"), "")


def db_connect():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RUNTIME / "queue.sqlite3", isolation_level=None, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS remote_jobs(
        id TEXT PRIMARY KEY, role TEXT, kind TEXT, steps INTEGER, status TEXT,
        worker TEXT, fence TEXT, expiry REAL, deadline REAL, created REAL, result TEXT)""")
    return db


class Coordinator(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def do_GET(self):
        try:
            self.auth()
            self.reply(405, {"error": "Use authenticated POST"})
        except PermissionError:
            self.reply(403, {"error": "Unauthorized"})

    def log_message(self, fmt, *args):
        # Never log headers or request bodies / bearer credentials.
        print("%s %s" % (self.command, self.path), flush=True)

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def auth(self):
        role = self.headers.get("X-ModelLab-Role", "")
        provided = self.headers.get("Authorization", "")
        expected = token(role) if role in {*ROLES, "admin"} else ""
        if len(expected) < 32 or not hmac.compare_digest(provided, "Bearer " + expected):
            raise PermissionError("Unauthorized")
        return role

    def body(self, max_bytes=MAX_JSON):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= max_bytes:
            raise ValueError("Invalid request size")
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise ValueError("Truncated request")
        return payload

    @staticmethod
    def fenced(db, role, body):
        row = db.execute("SELECT * FROM remote_jobs WHERE id=?", (body.get("id"),)).fetchone()
        if not row or row["role"] != role or row["status"] != "running" or not hmac.compare_digest(
                row["fence"] or "", str(body.get("fence", ""))):
            raise PermissionError("Invalid lease")
        if time.time() > min(row["expiry"], row["deadline"]):
            raise PermissionError("Lease expired; manual recovery required")
        return row

    def do_POST(self):
        db = None
        try:
            role = self.auth()
            # Artifact transfer is binary, bounded, authenticated and fenced.
            if self.path == "/artifact":
                self.upload_artifact(role)
                return
            body = json.loads(self.body())
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            db = db_connect()
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            if self.path == "/enqueue" and role == "admin":
                assigned, kind, steps = body.get("role"), body.get("kind"), body.get("steps", 1)
                if assigned not in ROLES or kind not in ROLES[assigned] or not valid_steps(kind, steps):
                    raise ValueError("Role or job limits invalid")
                job_id = uuid.uuid4().hex
                db.execute("INSERT INTO remote_jobs(id,role,kind,steps,status,created) VALUES(?,?,?,?,?,?)",
                           (job_id, assigned, kind, steps, "queued", now))
                value = {"id": job_id}
            elif self.path == "/status" and role == "admin":
                rows = []
                for row in db.execute("SELECT id,role,kind,steps,status,worker,expiry,deadline,created,result FROM remote_jobs ORDER BY created"):
                    r = dict(row)
                    r["lease_stale"] = r["status"] == "running" and now > min(r["expiry"], r["deadline"])
                    rows.append(r)
                value = {"jobs": rows}
            elif self.path == "/claim" and role in ROLES:
                worker = body.get("worker", "")
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", worker):
                    raise ValueError("Invalid worker label")
                # Deliberately serialize all jobs, including expired leases.
                # No stale process can race another writer until manual recovery.
                active = db.execute("SELECT id FROM remote_jobs WHERE status='running' LIMIT 1").fetchone()
                row = None if active else db.execute(
                    "SELECT * FROM remote_jobs WHERE role=? AND status='queued' ORDER BY created LIMIT 1", (role,)).fetchone()
                if row:
                    fence = secrets.token_hex(32)
                    deadline = now + MAX_SECONDS[row["kind"]] + 120
                    db.execute("UPDATE remote_jobs SET status='running',worker=?,fence=?,expiry=?,deadline=? WHERE id=?",
                               (worker, fence, now + LEASE, deadline, row["id"]))
                    value = {k: row[k] for k in ("id", "kind", "steps")}
                    value.update(fence=fence, deadline=deadline)
                else:
                    value = {"id": None}
            elif self.path == "/heartbeat" and role in ROLES:
                row = self.fenced(db, role, body)
                db.execute("UPDATE remote_jobs SET expiry=? WHERE id=?", (min(now + LEASE, row["deadline"]), row["id"]))
                value = {"ok": True}
            elif self.path == "/result" and role in ROLES:
                row = self.fenced(db, role, body)
                status = body.get("status")
                if status not in {"complete", "failed"}:
                    raise ValueError("Invalid result status")
                artifact = body.get("artifact")
                if status == "complete" and training_job(row["kind"]):
                    if not isinstance(artifact, dict):
                        raise ValueError("Training requires a checkpoint manifest")
                    digest = artifact.get("sha256", "")
                    dataset = artifact.get("dataset_id", "")
                    if not re.fullmatch(r"[0-9a-f]{64}", digest) or not re.fullmatch(r"[0-9a-f]{64}", dataset):
                        raise ValueError("Invalid artifact hash or dataset fingerprint")
                    path = RUNTIME / "artifacts" / row["id"] / digest
                    if not path.is_file() or path.stat().st_size != artifact.get("bytes"):
                        raise ValueError("Artifact not uploaded or byte length mismatch")
                    if type(artifact.get("step")) is not int or artifact["step"] < 1:
                        raise ValueError("Invalid checkpoint step")
                    if not isinstance(artifact.get("config"), dict):
                        raise ValueError("Missing model configuration")
                summary = {"message": str(body.get("message", ""))[:500], "artifact": artifact}
                db.execute("UPDATE remote_jobs SET status=?,result=? WHERE id=?",
                           (status, json.dumps(summary), row["id"]))
                value = {"ok": True}
            elif self.path == "/abandon" and role == "admin":
                # Manual operator action AFTER independently confirming process stopped.
                if body.get("confirmed_stopped") is not True:
                    raise ValueError("Confirm worker process stopped")
                row = db.execute("SELECT * FROM remote_jobs WHERE id=? AND status='running'", (body.get("id"),)).fetchone()
                if not row or now <= min(row["expiry"], row["deadline"]):
                    raise ValueError("Only a stale running job can be abandoned")
                db.execute("UPDATE remote_jobs SET status='abandoned',result='Operator verified process stopped' WHERE id=?", (row["id"],))
                value = {"ok": True}
            else:
                raise PermissionError("Forbidden route")
            db.execute("COMMIT")
            self.reply(200, value)
        except PermissionError as exc:
            if db and db.in_transaction:
                db.execute("ROLLBACK")
            self.reply(403, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            if db and db.in_transaction:
                db.execute("ROLLBACK")
            self.reply(400, {"error": str(exc)})
        except Exception:
            if db and db.in_transaction:
                db.execute("ROLLBACK")
            self.reply(500, {"error": "Coordinator failure; inspect local server"})
        finally:
            if db:
                db.close()

    def upload_artifact(self, role):
        if role not in ROLES:
            raise PermissionError("Only workers upload")
        job_id = self.headers.get("X-Job", "")
        fence = self.headers.get("X-Fence", "")
        digest = self.headers.get("X-SHA256", "")
        if not re.fullmatch(r"[0-9a-f]{32}", job_id) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid artifact destination")
        with closing(db_connect()) as db:
            job = self.fenced(db, role, {"id": job_id, "fence": fence})
            if not training_job(job["kind"]):
                raise PermissionError("Only training jobs upload checkpoints")
            data = self.body(MAX_ARTIFACT)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Artifact hash mismatch")
            # Recheck after the transfer; do not accept an expired writer.
            self.fenced(db, role, {"id": job_id, "fence": fence})
            directory = RUNTIME / "artifacts" / job_id
            directory.mkdir(parents=True, exist_ok=True)
            temp = directory / (uuid.uuid4().hex + ".tmp")
            with temp.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, directory / digest)
        self.reply(200, {"sha256": digest})


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(port, role, endpoint, payload, extra=None):
    secret = token(role)
    if len(secret) < 32:
        raise SystemExit(f"Set MODELLAB_TOKEN_{role.upper().replace('-', '_')} (32+ characters) privately")
    headers = {"X-ModelLab-Role": role, "Authorization": "Bearer " + secret,
               "Content-Type": "application/json"}
    data = json.dumps(payload).encode() if extra is None else payload
    if extra:
        headers.update(extra)
    req = Request(f"http://127.0.0.1:{port}/{endpoint}", data=data, headers=headers, method="POST")
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=30) as resp:
        return json.load(resp)


def worker(port, role, name):
    job = api(port, role, "claim", {"worker": name})
    if job["id"] is None:
        print("No claimable jobs.")
        return
    job_id, kind, steps = job["id"], job["kind"], job["steps"]
    if kind not in ROLES[role] or not valid_steps(kind, steps):
        raise ValueError("Unexpected job received")
    lease = {"id": job_id, "fence": job["fence"]}
    local = RUNTIME / "worker-runs" / job_id
    local.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(ROOT / ("test_model.py" if kind == "test" else "prepare_data.py"))]
    if training_job(kind):
        cmd = training_command(kind, steps, local)
    artifact = None
    try:
        with (local / "job.log").open("wb") as log:
            with subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, shell=False) as proc:
                started = time.monotonic()
                try:
                    while proc.poll() is None:
                        if time.monotonic() - started >= MAX_SECONDS[kind]:
                            raise TimeoutError("Job runtime cap exceeded")
                        api(port, role, "heartbeat", lease)
                        for _ in range(5):
                            if proc.poll() is not None:
                                break
                            time.sleep(1)
                except BaseException:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise
                if proc.returncode != 0:
                    raise RuntimeError(f"Child exited {proc.returncode}")
        api(port, role, "heartbeat", lease)
        if training_job(kind):
            digest = save_artifact(local / "latest.pt", job_id, local)
            store = ROOT / ".lab" / "artifacts" / digest
            artifact = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
            data = (store / "latest.pt").read_bytes()
            api(port, role, "artifact", data, {"X-Job": job_id, "X-Fence": job["fence"],
                "X-SHA256": digest, "Content-Type": "application/octet-stream"})
        result = {**lease, "status": "complete", "message": "Completed; local log retained", "artifact": artifact}
    except Exception as exc:
        result = {**lease, "status": "failed", "message": str(exc)[:300]}
    api(port, role, "result", result)
    print(job_id, result["status"])
    if result["status"] != "complete":
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("serve")
    q = sub.add_parser("enqueue")
    q.add_argument("kind", choices=MAX_SECONDS)
    q.add_argument("--role", choices=ROLES, required=True)
    q.add_argument("--steps", type=int, default=1)
    w = sub.add_parser("work")
    w.add_argument("--role", choices=ROLES, required=True)
    w.add_argument("--worker", default="local")
    sub.add_parser("status")
    x = sub.add_parser("abandon")
    x.add_argument("id")
    x.add_argument("--confirmed-stopped", action="store_true", required=True)
    a = p.parse_args()
    if a.command == "serve":
        if len(token("admin")) < 32:
            p.error("Set admin secret privately before launching")
        if not any(len(token(role)) >= 32 for role in ROLES):
            p.error("Set at least one private role secret")
        configured = [token(role) for role in (*ROLES, "admin") if token(role)]
        if len(configured) != len(set(configured)) or any(len(value) < 32 for value in configured):
            p.error("Configured role secrets must be different, 32+ characters")
        # NEVER listen on 0.0.0.0; expose only via trusted SSH port forwarding.
        with ThreadingHTTPServer(("127.0.0.1", a.port), Coordinator) as server:
            print(f"Private coordinator on loopback port {a.port}", flush=True)
            server.serve_forever()
    elif a.command == "enqueue":
        print(api(a.port, "admin", "enqueue", {"kind": a.kind, "role": a.role, "steps": a.steps}))
    elif a.command == "status":
        print(json.dumps(api(a.port, "admin", "status", {}), indent=2))
    elif a.command == "abandon":
        print(api(a.port, "admin", "abandon", {"id": a.id, "confirmed_stopped": a.confirmed_stopped}))
    else:
        worker(a.port, a.role, a.worker)


if __name__ == "__main__":
    main()
