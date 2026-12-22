"""Loopback integration test: ephemeral in-memory secrets, no external network."""
import json
from contextlib import closing
import os
import secrets
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
from urllib.error import HTTPError

import remote_lab as lab

for role in ("ADMIN", "LAPTOP_CPU", "DESKTOP_GPU"):
    os.environ["MODELLAB_TOKEN_" + role] = secrets.token_hex(24)

# Test server database/registry are independent of the operator's actual queue.
with tempfile.TemporaryDirectory(prefix="modellab-test-") as tmp:
    lab.RUNTIME = Path(tmp)
    with ThreadingHTTPServer(("127.0.0.1", 0), lab.Coordinator) as server:
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def expect_denied(role, route, body):
                try:
                    lab.api(port, role, route, body)
                except HTTPError as exc:
                    assert exc.code in (400, 403)
                else:
                    raise AssertionError("Unexpected authorization success")

            expect_denied("laptop-cpu", "enqueue", {"kind": "test", "role": "laptop-cpu"})
            expect_denied("admin", "enqueue", {"kind": "train-gpu", "role": "laptop-cpu", "steps": 20})
            expect_denied("admin", "enqueue", {"kind": "train-gpu", "role": "desktop-gpu", "steps": 1001})
            expect_denied("admin", "enqueue", {"kind": "benchmark-5m", "role": "laptop-cpu", "steps": 1})
            expect_denied("admin", "enqueue", {"kind": "benchmark-5m", "role": "desktop-gpu", "steps": 21})
            from orchestrate import training_command, BENCHMARK_FLAGS
            assert training_command("benchmark-5m", 20, lab.RUNTIME)[-len(BENCHMARK_FLAGS):] == BENCHMARK_FLAGS
            j = lab.api(port, "admin", "enqueue", {"kind": "test", "role": "laptop-cpu", "steps": 1})
            assert lab.api(port, "desktop-gpu", "claim", {"worker": "gpu"})["id"] is None
            subprocess.run([sys.executable, str(lab.ROOT / "remote_lab.py"), "--port", str(port),
                            "work", "--role", "laptop-cpu", "--worker", "integration"], check=True, timeout=150)
            status = lab.api(port, "admin", "status", {})["jobs"]
            assert status[0]["id"] == j["id"] and status[0]["status"] == "complete"
            job = lab.api(port, "admin", "enqueue", {"kind": "test", "role": "laptop-cpu"})
            claimed = lab.api(port, "laptop-cpu", "claim", {"worker": "integration"})
            assert claimed["id"] == job["id"]
            expect_denied("laptop-cpu", "heartbeat", {"id": claimed["id"], "fence": "wrong"})
            with closing(lab.db_connect()) as db:
                db.execute("UPDATE remote_jobs SET expiry=0 WHERE id=?", (claimed["id"],))
            expect_denied("laptop-cpu", "heartbeat", {"id": claimed["id"], "fence": claimed["fence"]})
            lab.api(port, "admin", "enqueue", {"kind": "test", "role": "laptop-cpu"})
            assert lab.api(port, "laptop-cpu", "claim", {"worker": "another"})["id"] is None
            lab.api(port, "admin", "abandon", {"id": claimed["id"], "confirmed_stopped": True})
            assert lab.api(port, "laptop-cpu", "claim", {"worker": "another"})["id"] is not None
            gpu = lab.api(port, "admin", "enqueue", {"kind": "benchmark-5m", "role": "desktop-gpu", "steps": 20})
            assert any(r["id"] == gpu["id"] and r["status"] == "queued" for r in lab.api(port, "admin", "status", {})["jobs"])
            print("PASS: loopback worker test, role restrictions, step cap, fencing, stale lease, explicit recovery")
        finally:
            server.shutdown()
