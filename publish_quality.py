"""Explicitly publish quality metadata ONLY to a verified private model repository."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from checkpoint_sync import ROOT, CAP, HEX, REPO, checked, digest
from model_quality import MIN_IMPROVEMENT, validate_config

GROUP_LIMIT = 12
JSON_CAP = 16_384
FIELDS = {"group", "dataset_id", "config", "step", "checkpoint_sha256", "bundle",
          "bundle_sha256", "recipe", "validation_tokens", "validation_loss", "perplexity", "accuracy"}


def validate(record, group):
    if set(record) != FIELDS or record["group"] != group or not HEX.fullmatch(group):
        raise ValueError("Invalid quality pointer schema")
    validate_config(record["config"])
    for key in ("dataset_id", "checkpoint_sha256", "bundle_sha256"):
        if not isinstance(record[key], str) or not HEX.fullmatch(record[key]):
            raise ValueError("Invalid quality pointer hash")
    if record["bundle"] != record["checkpoint_sha256"] + "-portable.zip":
        raise ValueError("Invalid quality bundle name")
    recipe = record["recipe"]
    if (not isinstance(recipe, dict) or set(recipe) != {"protocol","seed","rounds","batch_size",
            "threads","tokenizer","torch"} or recipe["protocol"] != 1 or recipe["seed"] != 1_000_000
            or recipe["rounds"] != 16 or recipe["batch_size"] != 1 or recipe["threads"] != 1
            or recipe["tokenizer"] != "byte-256" or not isinstance(recipe["torch"], str)
            or not re.fullmatch(r"[0-9A-Za-z.+_-]{1,64}", recipe["torch"])):
        raise ValueError("Invalid quality recipe")
    expected = hashlib.sha256(json.dumps({"dataset_id": record["dataset_id"], "config": record["config"],
                            "recipe": recipe}, sort_keys=True).encode()).hexdigest()
    if expected != group:
        raise ValueError("Quality group fingerprint mismatch")
    if type(record["step"]) is not int or record["step"] < 1 or record["validation_tokens"] != 16 * record["config"]["context"]:
        raise ValueError("Invalid quality metric count")
    for k in ("validation_loss", "perplexity", "accuracy"):
        v = record[k]
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError("Invalid quality metric")
    if not 0 <= record["validation_loss"] <= 100 or not 0 <= record["accuracy"] <= 1:
        raise ValueError("Out-of-range quality metric")
    if not math.isclose(math.exp(record["validation_loss"]), record["perplexity"], rel_tol=1e-7):
        raise ValueError("Inconsistent perplexity")


def read_json(path):
    if path.stat().st_size > JSON_CAP:
        raise ValueError("Pointer exceeds size limit")
    return json.loads(path.read_text(encoding="utf-8"))


def verified_remote(record, files):
    entry = files.get("checkpoints/" + record["bundle"])
    if entry is None:
        return False
    lfs = getattr(entry, "lfs", None)
    expected = getattr(lfs, "sha256", None)
    return expected == record["bundle_sha256"] and 0 < (getattr(entry, "size", None) or 0) <= CAP


def publish(api, repo, root, make_operation):
    local = root / ".lab" / "quality"
    if not REPO.fullmatch(repo):
        raise ValueError("Invalid exact repository identifier")
    info = api.model_info(repo, revision="main", timeout=30, files_metadata=True, token=True)
    if (getattr(info, "private", None) is not True or info.id.lower() != repo.lower()
            or not re.fullmatch(r"[0-9a-f]{40}", info.sha or "") or info.siblings is None):
        raise ValueError("Private repository identity/commit not verified")
    inventory = {f.rfilename: f for f in info.siblings}
    changes = []
    dirs = sorted(p for p in local.glob("*") if p.is_dir() and HEX.fullmatch(p.name))
    if len(dirs) > GROUP_LIMIT:
        raise ValueError("Too many groups; operator review required")
    for directory in dirs:
        group = directory.name
        for kind in ("latest", "best"):
            path = directory / (kind + ".json")
            if not path.is_file():
                continue
            record = read_json(checked(path, local))
            validate(record, group)
            # A missing server-side archive simply waits for the backup worker.
            if not verified_remote(record, inventory):
                continue
            bundle = checked(root / ".lab" / "checkpoint-backups" / record["bundle"],
                             root / ".lab" / "checkpoint-backups")
            if bundle.stat().st_size > CAP or digest(bundle) != record["bundle_sha256"]:
                raise ValueError("Local archive changed after evaluation")
            destination = f"quality/{group}/{kind}.json"
            prior = inventory.get(destination)
            if prior:
                if not 0 < (getattr(prior, "size", None) or 0) <= JSON_CAP:
                    raise ValueError("Remote pointer exceeds permitted size")
                previous = read_json(Path(api.hf_hub_download(repo, destination, repo_type="model",
                    revision=info.sha, token=True, etag_timeout=30)))
                validate(previous, group)
                if not verified_remote(previous, inventory):
                    raise ValueError("Previous remote pointer archive not verified")
                if previous == record:
                    continue
                if kind == "latest" and record["step"] <= previous["step"]:
                    continue
                if kind == "best" and record["validation_loss"] >= previous["validation_loss"] - MIN_IMPROVEMENT:
                    continue
            changes.append(make_operation(path_in_repo=destination, path_or_fileobj=json.dumps(record,
                            sort_keys=True, indent=2).encode()))
    if changes:
        # Compare-and-swap parent revision prevents lost updates from parallel workers.
        api.create_commit(repo_id=repo, operations=changes, revision="main", repo_type="model",
                          token=True, parent_commit=info.sha, commit_message="Refresh verified ModelLab quality pointers")
    return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--once", action="store_true", help="One bounded sync; default repeats every 15 minutes")
    parser.add_argument("--internal", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not REPO.fullmatch(args.repo):
        parser.error("Use exact private model repo namespace/name")
    if args.internal:
        from huggingface_hub import HfApi, CommitOperationAdd, get_token
        if not get_token():
            raise SystemExit("Authentication required")
        count = publish(HfApi(endpoint="https://huggingface.co"), args.repo, ROOT, CommitOperationAdd)
        print(f"Verified private metadata pointers updated: {count}", flush=True)
        return
    out = ROOT / ".lab" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "publish.lock"
    try:
        with lock.open("x") as f:
            f.write(str(__import__("os").getpid()))
    except FileExistsError:
        raise SystemExit("Publisher locked; verify old process stopped before removing lock")
    try:
        while True:
            try:
                proc = subprocess.run([sys.executable, str(ROOT / "publish_quality.py"), "--repo", args.repo,
                            "--internal"], timeout=180, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                if proc.returncode:
                    raise RuntimeError("Publication deferred")
                # Child emits only number of updated pointers.
                print(proc.stdout.strip(), flush=True)
            except Exception:
                print("Private quality metadata not updated; retry next poll.", flush=True)
                if args.once:
                    raise SystemExit(1)
            if args.once:
                return
            time.sleep(900)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
