"""Independent checkpoint backup and optional private Hugging Face upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from prepare_data import ROOT, ALLOWED_LICENSES

CAP = 128 * 1024**2
MAX_VERSIONS = 12
LOCAL_CAP = 2 * 1024**3
MIN_PERIOD = 1800
HEX = re.compile(r"[0-9a-f]{64}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, base):
    path = path.resolve(strict=True)
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ValueError("Unsafe source path")
    return path


def write_state(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def dataset_files(root, data_id):
    if not isinstance(data_id, str) or not HEX.fullmatch(data_id):
        raise ValueError("Invalid dataset fingerprint")
    folder = root / "data" / "snapshots" / data_id
    files = {name: checked(folder / name, root) for name in ("train.bin", "val.bin", "manifest.json")}
    if sum(p.stat().st_size for p in files.values()) > CAP:
        raise ValueError("Dataset exceeds backup limit")
    manifest = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
    train, val = digest(files["train.bin"]), digest(files["val.bin"])
    expected = hashlib.sha256((train + val).encode()).hexdigest()
    if (expected != data_id or manifest.get("id") != data_id or
            manifest.get("train_sha256") != train or manifest.get("val_sha256") != val or
            manifest.get("train_tokens") != files["train.bin"].stat().st_size or
            manifest.get("val_tokens") != files["val.bin"].stat().st_size):
        raise ValueError("Dataset manifest or bytes mismatch")
    # Cloud transfer is allowed only for the currently reviewed public source list.
    approved = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    entries = manifest.get("sources", [])
    public = bool(entries) and all(
        {k: v for k, v in entry.items() if k not in {"clean_sha256", "characters"}} in approved
        and entry.get("kind") in {"gutenberg", "https-text"}
        and entry.get("license") in ALLOWED_LICENSES
        and str(entry.get("url", "")).startswith("https://")
        and str(entry.get("license_url", "")).startswith("https://")
        for entry in entries)
    return files, public


def snapshot(root, source, out, include_data, load_checkpoint=None):
    source = checked(source, root)
    if source.name != "latest.pt" or source.stat().st_size > CAP:
        raise ValueError("Expected bounded locally owned latest.pt")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=out) as tmp:
        temp = Path(tmp)
        copy = temp / "latest.pt"
        shutil.copyfile(source, copy)
        ck_hash = digest(copy)
        if digest(source) != ck_hash:
            raise ValueError("Trainer checkpoint changed during copy; retry later")
        if load_checkpoint is None:
            from train_gpt import checkpoint_read
            load_checkpoint = checkpoint_read  # torch.load(weights_only=True)
        state = load_checkpoint(copy)
        step = state.get("step")
        if type(step) is not int or step < 1 or not isinstance(state.get("config"), dict):
            raise ValueError("Invalid checkpoint metadata")
        files, public = dataset_files(root, state.get("dataset_id"))
        name = f"{ck_hash}-{'portable' if include_data else 'weights'}.zip"
        destination = out / name
        if destination.exists():
            with zipfile.ZipFile(destination) as z:
                if hashlib.sha256(z.read("latest.pt")).hexdigest() != ck_hash:
                    raise ValueError("Existing backup failed checkpoint integrity check")
            return destination, public
        existing = list(out.glob("*.zip"))
        size = copy.stat().st_size + sum(p.stat().st_size for p in files.values())
        if size > CAP or len(existing) >= MAX_VERSIONS or sum(p.stat().st_size for p in existing) + size > LOCAL_CAP:
            raise ValueError("Local backup quota reached; operator review required")
        metadata = {"sha256": ck_hash, "step": step, "dataset_id": state["dataset_id"],
                    "config": state["config"], "dataset_included": include_data}
        bundle = temp / name
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            z.write(copy, "latest.pt")
            z.writestr("checkpoint.json", json.dumps(metadata, indent=2))
            if include_data:
                for key, path in files.items():
                    z.write(path, f"data/snapshots/{state['dataset_id']}/{key}")
        # Read only after closing the writer (Windows ZIP path normalization).
        with zipfile.ZipFile(bundle) as z:
            if include_data:
                m = json.loads(z.read(f"data/snapshots/{state['dataset_id']}/manifest.json"))
                hashes = []
                for key in ("train", "val"):
                    data = z.read(f"data/snapshots/{state['dataset_id']}/{key}.bin")
                    h = hashlib.sha256(data).hexdigest()
                    hashes.append(h)
                    if h != m[key + "_sha256"]:
                        raise ValueError("Dataset changed during backup")
                if m["id"] != state["dataset_id"] or hashlib.sha256("".join(hashes).encode()).hexdigest() != state["dataset_id"]:
                    raise ValueError("Dataset manifest changed during backup")
        if bundle.stat().st_size > CAP:
            raise ValueError("Portable bundle exceeds cap")
        os.replace(bundle, destination)
        print(f"Local backup saved: step {step}, {destination.name}", flush=True)
        return destination, public


def upload(api, repo, bundle):
    # Fail closed if privacy, identity, revision or file list cannot be verified.
    info = api.model_info(repo, revision="main", timeout=30, files_metadata=True, token=True)
    if getattr(info, "private", None) is not True or info.id.lower() != repo.lower() or not info.sha:
        raise ValueError("Private destination could not be verified")
    remote = "checkpoints/" + bundle.name
    siblings = info.siblings
    if siblings is None:
        raise ValueError("Remote inventory unavailable")
    files = [f for f in siblings if f.rfilename.startswith("checkpoints/") and f.rfilename.endswith(".zip")]
    # A previous response may have been lost. Verify content hash using LFS metadata
    # before treating an existing remote version as a successful upload.
    for f in files:
        if f.rfilename == remote:
            lfs = getattr(f, "lfs", None)
            remote_hash = getattr(lfs, "sha256", None)
            if remote_hash == digest(bundle):
                return
            raise ValueError("Remote version already exists but hash is unverified")
    if len(files) >= MAX_VERSIONS or any(getattr(f, "size", None) is None for f in files):
        raise ValueError("Remote version quota or inventory incomplete")
    if sum(f.size for f in files) + bundle.stat().st_size > LOCAL_CAP:
        raise ValueError("Remote storage quota reached")
    api.upload_file(path_or_fileobj=str(bundle), path_in_repo=remote, repo_id=repo,
                    repo_type="model", revision="main", token=True, parent_commit=info.sha,
                    commit_message="Back up verified ModelLab checkpoint")


def run_once(root, source, out, state_file, repo=None, include_data=False, now=None, uploader=None):
    now = time.time() if now is None else now
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    if now - state.get("last_sample", 0) < MIN_PERIOD:
        return
    outfile, public = snapshot(root, source, out, include_data)
    state["last_sample"] = now
    write_state(state_file, state)
    if not repo or not public:
        if repo and not public:
            print("Cloud backup skipped: dataset is not on the reviewed public-source list.", flush=True)
        return
    key = repo.lower() + ":" + outfile.name
    if key in state.get("uploaded", {}):
        return
    if now - state.get("last_attempt", 0) < MIN_PERIOD:
        return
    state["last_attempt"] = now
    write_state(state_file, state)
    try:
        if uploader:
            uploader(repo, outfile)
        else:
            # One bounded attempt; a new poll tries again after 30 minutes.
            subprocess.run([sys.executable, str(root / "checkpoint_sync.py"), "--upload-one", str(outfile),
                            "--repo", repo], timeout=600, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        print("Cloud backup unavailable; local backup retained. Check private repo, auth or quota.", flush=True)
        return
    state.setdefault("uploaded", {})[key] = now
    write_state(state_file, state)
    print("Private checkpoint upload completed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "gpt-run" / "latest.pt")
    parser.add_argument("--repo", help="Existing private Hugging Face model repo namespace/name")
    parser.add_argument("--interval", type=int, default=900, help="Poll interval (minimum 900 seconds)")
    parser.add_argument("--include-data", action="store_true", help="Include verified train/val snapshot")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--upload-one", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.interval < 900 or (args.repo and not REPO.fullmatch(args.repo)):
        parser.error("Use interval >=900 and a namespace/name repo identifier")
    out = ROOT / ".lab" / "checkpoint-backups"
    out.mkdir(parents=True, exist_ok=True)
    if args.upload_one:
        # Internal subprocess, never run directly: constrained to backup ZIP.
        bundle = checked(args.upload_one, out)
        if not args.repo or not re.fullmatch(r"[0-9a-f]{64}-(portable|weights)\.zip", bundle.name):
            parser.error("Invalid internal upload")
        with zipfile.ZipFile(bundle) as z:
            meta = json.loads(z.read("checkpoint.json"))
            if hashlib.sha256(z.read("latest.pt")).hexdigest() != meta["sha256"] or not bundle.name.startswith(meta["sha256"]):
                raise ValueError("Backup does not match checkpoint fingerprint")
            _, public = dataset_files(ROOT, meta["dataset_id"])
            if not public:
                raise ValueError("Unreviewed dataset cannot be uploaded")
            expected = {"latest.pt", "checkpoint.json"}
            if meta.get("dataset_included") is True:
                expected |= {f"data/snapshots/{meta['dataset_id']}/{n}" for n in ("manifest.json","train.bin","val.bin")}
            if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
                raise ValueError("Unexpected files in backup")
            if sum(item.file_size for item in z.infolist()) > CAP:
                raise ValueError("Backup content exceeds limit")
            if meta.get("dataset_included") is True:
                files, _ = dataset_files(ROOT, meta["dataset_id"])
                for name, path in files.items():
                    archived = z.read(f"data/snapshots/{meta['dataset_id']}/{name}")
                    if hashlib.sha256(archived).hexdigest() != digest(path):
                        raise ValueError("Archive data differs from reviewed snapshot")
        from huggingface_hub import HfApi, get_token
        if not get_token():
            raise SystemExit("Hugging Face authentication required")
        upload(HfApi(endpoint="https://huggingface.co"), args.repo, bundle)
        return
    lock = out / "sync.lock"
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Sync locked. Verify old sync process stopped before removing lock.")
    try:
        while True:
            try:
                run_once(ROOT, args.source, out, out / "state.json", args.repo, args.include_data)
            except Exception as exc:
                print("Backup deferred:", type(exc).__name__, "(inspect local checkpoint, dataset or quota)", flush=True)
                if args.once:
                    raise SystemExit(1)
            if args.once:
                return
            time.sleep(args.interval)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
