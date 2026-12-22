"""Offline, independent quality evaluator for locally generated portable backups."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import zipfile
from checkpoint_sync import CAP, HEX, checked, dataset_files, digest, write_state
from prepare_data import ROOT

ROUNDS = 16
SEED = 1_000_000
MIN_IMPROVEMENT = 0.001
MIN_POLL = 900
NAME = re.compile(r"([0-9a-f]{64})-portable\.zip")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_config(cfg):
    # Only bounded MiniGPT v1 architecture supported, not arbitrary remote models.
    bounds = {"context": 512, "dim": 256, "heads": 8, "layers": 6}
    if not isinstance(cfg, dict) or set(cfg) != set(bounds):
        raise ValueError("Unsupported checkpoint config")
    if any(type(cfg[k]) is not int or not 1 <= cfg[k] <= limit for k, limit in bounds.items()):
        raise ValueError("Architecture exceeds bounded CPU evaluation requirements")
    if cfg["dim"] % cfg["heads"]:
        raise ValueError("Invalid attention dimensions")


def verify_bundle(root, path):
    base = root / ".lab" / "checkpoint-backups"
    path = checked(path, base)
    match = NAME.fullmatch(path.name)
    if not match or path.stat().st_size > CAP:
        raise ValueError("Expected a bounded local portable ZIP")
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if len(infos) != 5 or sum(i.file_size for i in infos) > CAP:
            raise ValueError("Archive exceeds permitted content limits")
        if any(i.flag_bits & 1 for i in infos):
            raise ValueError("Encrypted archives unsupported")
        m = json.loads(z.read("checkpoint.json"))
        ident = m.get("dataset_id")
        if not isinstance(ident, str) or not HEX.fullmatch(ident):
            raise ValueError("Invalid snapshot identity")
        expected = {"checkpoint.json", "latest.pt"} | {
            f"data/snapshots/{ident}/{name}" for name in ("train.bin", "val.bin", "manifest.json")}
        if set(z.namelist()) != expected:
            raise ValueError("Unexpected archive members")
        if m.get("dataset_included") is not True or type(m.get("step")) is not int or m["step"] < 1:
            raise ValueError("Invalid checkpoint metadata")
        validate_config(m.get("config"))
        weights = z.read("latest.pt")
        if sha(weights) != match[1] or m.get("sha256") != match[1]:
            raise ValueError("Checkpoint fingerprint mismatch")
        # Compare each archived file against its locally trusted dataset snapshot.
        files, _ = dataset_files(root, ident)
        for name, local in files.items():
            data = z.read(f"data/snapshots/{ident}/{name}")
            if sha(data) != digest(local):
                raise ValueError("Archived dataset differs from trusted local snapshot")
        val = z.read(f"data/snapshots/{ident}/val.bin")
        if len(val) <= m["config"]["context"]:
            raise ValueError("Validation corpus too short")
    return m, weights, val, digest(path)


def measure(root, path):
    import torch
    import torch.nn.functional as F
    from train_gpt import MiniGPT, VERSION, batch
    # This process is independent of the trainer and deliberately uses one CPU thread.
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    meta, weights, val, zip_hash = verify_bundle(root, path)
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    if (state.get("version") != VERSION or state.get("step") != meta["step"]
            or state.get("config") != meta["config"] or state.get("dataset_id") != meta["dataset_id"]):
        raise ValueError("Tensor checkpoint metadata mismatch")
    model = MiniGPT(meta["config"])
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    tokens = torch.frombuffer(bytearray(val), dtype=torch.uint8)
    total, correct, n = 0.0, 0, 0
    with torch.inference_mode():
        for i in range(ROUNDS):
            x, y = batch(tokens, meta["config"], 1, SEED + i, "cpu")
            logits = model(x)
            total += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            correct += (logits.argmax(-1) == y).sum().item()
            n += y.numel()
    loss = total / n
    if not math.isfinite(loss) or loss < 0 or loss > 100:
        raise ValueError("Non-finite or implausible validation loss")
    recipe = {"protocol": 1, "seed": SEED, "rounds": ROUNDS, "batch_size": 1,
              "threads": 1, "tokenizer": "byte-256", "torch": str(torch.__version__)}
    group = sha(json.dumps({"dataset_id": meta["dataset_id"], "config": meta["config"],
                            "recipe": recipe}, sort_keys=True).encode())
    return {"group": group, "dataset_id": meta["dataset_id"], "config": meta["config"],
            "step": meta["step"], "checkpoint_sha256": meta["sha256"], "bundle": path.name,
            "bundle_sha256": zip_hash, "recipe": recipe, "validation_tokens": n,
            "validation_loss": loss, "perplexity": math.exp(loss), "accuracy": correct/n}


def promote(out, record):
    group = record["group"]
    if not HEX.fullmatch(group):
        raise ValueError("Invalid evaluation group")
    directory = out / group
    directory.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = directory / "latest.json", directory / "best.json"
    latest = json.loads(latest_path.read_text()) if latest_path.exists() else None
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    for p in (latest, best):
        if p and (p["group"] != group or p["config"] != record["config"]
                  or p["dataset_id"] != record["dataset_id"] or p["recipe"] != record["recipe"]):
            raise ValueError("Evaluation identities disagree")
    # A lower or equal step never overwrites latest, even if its loss is better.
    latest_selected = latest is None or record["step"] > latest["step"]
    if latest_selected:
        write_state(latest_path, record)
    # Every checkpoint with matching dataset, architecture and recipe competes for best,
    # including an older step or a separate artifact at the same step.
    improved = best is None or record["validation_loss"] < best["validation_loss"] - MIN_IMPROVEMENT
    if improved:
        write_state(best_path, record)
    return latest_selected or record == latest, improved


def run_once(root, out, now=None):
    now = time.time() if now is None else now
    state_file = out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if now - state.get("last_poll", 0) < MIN_POLL:
        return
    # Take at most one newest untouched backup per poll. Do not extract ZIP files.
    files = sorted((root / ".lab" / "checkpoint-backups").glob("*-portable.zip"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    state["last_poll"] = now
    checked_names = state.setdefault("checked", [])
    path = next((p for p in files if p.name not in checked_names), None)
    write_state(state_file, state)
    if path is None:
        return
    result = measure(root, path)
    latest, best = promote(out, result)
    checked_names.append(path.name)
    write_state(state_file, state)
    print(f"Evaluated step {result['step']}: loss {result['validation_loss']:.4f}, "
          f"perplexity {result['perplexity']:.2f}; latest={latest}, best={best}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=900)
    args = parser.parse_args()
    if args.interval < MIN_POLL:
        parser.error("Polling interval must be at least 900 seconds")
    out = ROOT / ".lab" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "quality.lock"
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Quality worker locked; verify old process stopped before removing lock")
    try:
        while True:
            try:
                run_once(ROOT, out)
            except Exception as exc:
                # No credentials, corpus samples or raw exception content printed.
                print(f"Evaluation deferred: {type(exc).__name__}", flush=True)
                if args.once:
                    raise SystemExit(1)
            if args.once:
                return
            time.sleep(args.interval)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
