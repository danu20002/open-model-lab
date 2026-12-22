"""Stage licensed pinned datasets; never activate or execute downloaded text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import tempfile
import unicodedata
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MAX_FILE = 64 * 1024 * 1024
MAX_ROW = 128 * 1024
MAX_ROWS = 100_000
HOSTS = frozenset(("raw.githubusercontent.com", "huggingface.co",
                   "cdn-lfs.huggingface.co", "cdn-lfs.hf.co",
                   "cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co"))
SENSITIVE = re.compile(
    r"(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b|"
    r"\b(?:AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:password|api.?key|secret.?key)\s*[:=]\s*['\"][^'\"]{6,}['\"]|"
    r"(?<!\d)\+\d[\d ()-]{8,17}\d(?!\d)")
    
def sha(b):
    return hashlib.sha256(b).hexdigest()

def serialized(obj):
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")

def check_url(url):
    u = urlsplit(url)
    if u.scheme != "https" or u.hostname not in HOSTS or u.username or u.password or u.port not in (None, 443):
        raise ValueError("Disallowed dataset URL")
    return url

class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        if urlsplit(req.full_url).hostname == "raw.githubusercontent.com" and urlsplit(newurl).hostname != "raw.githubusercontent.com":
            raise ValueError("Unexpected GitHub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def fetch(url):
    check_url(url)
    opener = build_opener(HTTPSHandler(context=ssl.create_default_context()), SafeRedirect())
    req = Request(url, headers={"User-Agent": "ModelLab-licensed-datasets/1.0", "Accept-Encoding": "identity"})
    with opener.open(req, timeout=60) as response:
        check_url(response.url)
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Unexpected content encoding")
        if int(response.headers.get("Content-Length", "0")) > MAX_FILE:
            raise ValueError("Dataset too large")
        raw = response.read(MAX_FILE + 1)
        if len(raw) > MAX_FILE or not raw:
            raise ValueError("Dataset empty or too large")
        return raw

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def cached(root, name, revision, split, url, offline):
    p = root / "cache" / name / revision / (split + ".jsonl")
    digest = p.with_suffix(".sha256")
    if p.exists() and digest.exists():
        if p.stat().st_size > MAX_FILE:
            raise ValueError("Cache too large")
        raw = p.read_bytes()
        if sha(raw) != digest.read_text("ascii").strip():
            raise ValueError("Cache digest mismatch")
        return raw
    if offline:
        raise FileNotFoundError("Verified cache unavailable")
    raw = fetch(url)
    # Validate UTF-8 and JSONL before caching. No downloaded code is imported.
    list(rows(raw))
    atomic(p, raw)
    atomic(digest, sha(raw).encode("ascii"))
    return raw

def rows(raw):
    if len(raw) > MAX_FILE:
        raise ValueError("Input too large")
    for n, line in enumerate(raw.splitlines(), 1):
        if n > MAX_ROWS or len(line) > MAX_ROW:
            raise ValueError("Dataset exceeds row or record bound")
        if not line.strip():
            continue
        item = json.loads(line.decode("utf-8"))
        if not isinstance(item, dict):
            raise ValueError("Expected JSON object")
        yield item

def clean(s):
    if not isinstance(s, str):
        raise ValueError("Expected string field")
    s = unicodedata.normalize("NFC", s).replace("\r\n", "\n").replace("\r", "\n")
    if any(ord(c) < 32 and c not in "\n\t" for c in s):
        raise ValueError("Unexpected control character")
    return s.strip()

def record(name, split, item):
    if name == "gsm8k":
        q, a = clean(item["question"]), clean(item["answer"])
        if split not in ("train", "test"):
            raise ValueError("Invalid GSM8K split")
    elif name == "mbpp":
        task = item["task_id"]
        if type(task) is not int or not 1 <= task <= 974:
            raise ValueError("Unknown MBPP task ID")
        if task <= 10:
            return None
        split = "test" if task <= 510 else "validation" if task <= 600 else "train"
        q, a = clean(item["text"]), clean(item["code"])
    elif name == "dolly":
        q = clean(item["instruction"])
        context = clean(item["context"])
        a = clean(item["response"])
        q += ("\nContext: " + context) if context else ""
        split = "validation" if int(group_key(q)[:8], 16) % 10 == 0 else "train"
    else:
        raise ValueError("Unknown dataset")
    if not q or not a or SENSITIVE.search(q + "\n" + a):
        return None
    return split, group_key(q), f"Question: {q}\nAnswer: {a}\n\n"

def group_key(q):
    return sha(" ".join(q.casefold().split()).encode("utf-8"))

def stage(name, cfg, root, offline=False):
    records = {}
    digests = {}
    # Holdout wins over training when a normalized question occurs in both.
    ranks = {"train": 0, "validation": 1, "test": 2}
    removed = 0
    for split, url in sorted(cfg["files"].items()):
        if cfg["revision"] not in url:
            raise ValueError("Unpinned URL")
        raw = cached(root, name, cfg["revision"], split, url, offline)
        digests[split] = sha(raw)
        for item in rows(raw):
            row = record(name, split, item)
            if row is None:
                removed += 1
                continue
            actual, key, text = row
            prev = records.get(key)
            if prev is not None:
                removed += 1
                if ranks[prev[0]] >= ranks[actual]:
                    continue
            records[key] = (actual, text)
    payloads = {}
    counts = {}
    for split in ("train", "validation", "test"):
        values = [text for key, (actual, text) in sorted(records.items()) if actual == split]
        if values:
            payloads[split + ".txt"] = "".join(values).encode("utf-8")
            counts[split] = len(values)
    if not counts.get("train") or not (counts.get("validation") or counts.get("test")):
        raise ValueError("Both train and holdout records required")
    manifest = {"source": name, **cfg, "raw_sha256": digests,
                "counts": counts, "excluded_or_duplicate": removed,
                "files_sha256": {k: sha(v) for k, v in payloads.items()},
                "candidate_only": True, "format": "utf8 text; no tokenizer or training activation",
                "schema_version": 1}
    fingerprint = sha(serialized(manifest))
    out = root / "candidates" / "modern" / name / fingerprint
    if out.exists():
        for filename, checksum in manifest["files_sha256"].items():
            if sha((out / filename).read_bytes()) != checksum:
                raise ValueError("Existing staged corpus hash mismatch")
        if (out / "manifest.json").read_bytes() != serialized(manifest):
            raise ValueError("Existing manifest mismatch")
        return out, manifest
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".stage-") as tmp:
        p = Path(tmp) / "candidate"
        p.mkdir()
        for filename, data in payloads.items():
            atomic(p / filename, data)
        atomic(p / "manifest.json", serialized(manifest))
        p.rename(out)
    return out, manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("gsm8k", "mbpp", "dolly", "all"), required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    sources = json.loads((ROOT / "modern_sources.json").read_text("utf-8-sig"))
    names = sorted(sources) if args.source == "all" else [args.source]
    for name in names:
        path, manifest = stage(name, sources[name], ROOT / "data", args.offline)
        print(json.dumps({"source": name, "candidate": str(path), "counts": manifest["counts"],
                          "license": manifest["license"], "activated": False}))
if __name__ == "__main__":
    main()


