"""Collect only explicitly reviewed sources; preserve an immutable data snapshot."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20_000_000
ALLOWED_LICENSES = {"public-domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, content):
    # Temporary file on same filesystem: old version remains until write succeeds.
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def download(url):
    # TLS validation is always enabled. Windows curl uses its native trust store.
    if not url.startswith("https://"):
        raise ValueError("Only HTTPS source URLs are permitted.")
    try:
        req = Request(url, headers={"User-Agent": "MiniGPT-learning/1.0"})
        with urlopen(req, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
    except Exception:
        if os.name != "nt" or not shutil.which("curl.exe"):
            raise
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "download.txt"
            subprocess.run(["curl.exe", "--fail", "--location", "--proto", "=https",
                            "--proto-redir", "=https", "--max-time", "60",
                            "--max-filesize", str(MAX_BYTES), "--output",
                            str(path), url], check=True)
            data = path.read_bytes()
    if len(data) > MAX_BYTES:
        raise ValueError("Source exceeds the per-document size cap.")
    return data


def clean(raw, kind):
    text = raw.decode("utf-8-sig")
    if kind == "gutenberg":
        start = re.search(r"(?mi)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$", text)
        end = re.search(r"(?mi)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$", text)
        if not start or not end or start.end() >= end.start():
            raise ValueError("Invalid Gutenberg book markers.")
        text = text[start.end():end.start()]
    # Preserve language and punctuation, remove inconsistent line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) < 1000 or re.search(r"(?i)<(?:!doctype html|html\b)", text[:500]):
        raise ValueError("Source is too short or appears to be HTML.")
    return text


def prepare():
    # Source list is explicit. Never discover or crawl arbitrary websites.
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    if not sources or len(sources) > 30:
        raise ValueError("Use 1-30 reviewed sources per snapshot.")
    cache = ROOT / "data" / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    local = ROOT / "data" / "approved-local"
    local.mkdir(exist_ok=True)
    train_parts, val_parts, records = [], [], []
    seen = set()
    for entry in sources:
        name, kind = entry["id"], entry["kind"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid source id.")
        if entry["license"] not in ALLOWED_LICENSES or not entry.get("license_url"):
            raise ValueError(f"Review rights and attribution for {name} first.")
        if kind == "local":
            path = (local / entry["filename"]).resolve()
            if not path.is_relative_to(local.resolve()) or path.suffix.lower() != ".txt":
                raise ValueError("Only explicitly listed local .txt files are accepted.")
            if path.stat().st_size > MAX_BYTES:
                raise ValueError("Local file exceeds maximum size.")
            raw = path.read_bytes()
        elif kind in {"gutenberg", "https-text"}:
            url = entry["url"]
            # URL fingerprint prevents reusing stale data if the manifest changes.
            path = cache / (name + "-" + sha(url.encode())[:12] + ".txt")
            if not path.exists():
                print("Fetching:", name, flush=True)
                raw = download(url)
                clean(raw, kind)  # Reject unexpected or invalid content.
                atomic_write(path, raw)
            raw = path.read_bytes()
        else:
            raise ValueError("Unsupported source type.")
        text = clean(raw, kind)
        checksum = sha(text.encode("utf-8"))
        if checksum in seen:
            print("Skipping duplicate:", name)
            continue
        seen.add(checksum)
        # Hold out the tail of each book, rather than mixing test tokens into training.
        cut = int(len(text) * .9)
        train_parts.append(text[:cut])
        val_parts.append(text[cut:])
        records.append({**entry, "clean_sha256": checksum, "characters": len(text)})
    train = "\n\n".join(train_parts).encode("utf-8")
    val = "\n\n".join(val_parts).encode("utf-8")
    # A snapshot is immutable; checkpoint records its identity.
    data_id = sha((sha(train) + sha(val)).encode())
    folder = ROOT / "data" / "snapshots" / data_id
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(folder / "train.bin", train)
    atomic_write(folder / "val.bin", val)
    atomic_write(folder / "manifest.json", json.dumps({
        "id": data_id, "sources": records, "train_sha256": sha(train),
        "val_sha256": sha(val), "train_tokens": len(train), "val_tokens": len(val)
    }, indent=2).encode())
    print(f"Dataset {data_id[:12]}: {len(records)} documents; {len(train):,} train bytes, {len(val):,} validation bytes.")
    return data_id


def load(data_id):
    folder = ROOT / "data" / "snapshots" / data_id
    train = (folder / "train.bin").read_bytes()
    val = (folder / "val.bin").read_bytes()
    if sha((sha(train) + sha(val)).encode()) != data_id:
        raise ValueError("Dataset snapshot differs from checkpoint.")
    return train, val


if __name__ == "__main__":
    prepare()
