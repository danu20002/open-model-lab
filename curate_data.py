"""Bounded Project Gutenberg mirror collector. Stages candidates only, never live data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPSHandler, HTTPRedirectHandler, ProxyHandler

from prepare_data import ROOT, clean, sha, atomic_write
from checkpoint_sync import checked

MIRROR = "https://gutenberg.pglaf.org/"
MAX_FILE = 8 * 1024**2
MAX_CORPUS = 96 * 1024**2
MAX_CACHE = 512 * 1024**2
MAX_SNAPSHOTS = 8
MAX_CATALOG = 300
DELAY = 3
MAX_DOWNLOADS = 20


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def canonical_json(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")


def approved_catalog(path):
    if path.stat().st_size > 512 * 1024:
        raise ValueError("Catalog exceeds size limit")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_CATALOG:
        raise ValueError("Catalog must contain 1-300 reviewed records")
    ids = set()
    for r in records:
        item = r.get("id")
        if type(item) is not int or not 1 <= item <= 999999 or item in ids:
            raise ValueError("Duplicate or invalid reviewed Gutenberg ID")
        ids.add(item)
        if (r.get("reviewed") is not True or r.get("language") != "en" or r.get("license") != "public-domain"
                or type(r.get("death_year")) is not int or not 1 <= r["death_year"] <= 1927
                or r.get("source_url") != f"https://www.gutenberg.org/ebooks/{item}"):
            raise ValueError("Unreviewed language, public-domain status or author life dates")
        for key in ("title", "author"):
            if not isinstance(r.get(key), str) or not 1 <= len(r[key]) <= 500:
                raise ValueError("Catalog author/title missing")
        if r.get("work_group") is not None and (not isinstance(r["work_group"], str) or len(r["work_group"]) > 200):
            raise ValueError("Invalid work grouping")
    return sorted(records, key=lambda r: (r["id"] != 3300, r["id"]))


def urls(item):
    prefix = "/".join(str(item)[:-1]) or "0"
    base = f"{MIRROR}{prefix}/{item}/{item}"
    return [base + "-0.txt", base + ".txt"]


def fetch(url):
    # Only generated allowlist URLs may be requested. TLS, no redirects and no fallback host.
    if not re.fullmatch(r"https://gutenberg\.pglaf\.org/(?:[0-9]/)+[0-9]+/[0-9]+(?:-0)?\.txt", url):
        raise ValueError("Unapproved mirror URL")
    opener = build_opener(ProxyHandler(), HTTPSHandler(context=ssl.create_default_context()), NoRedirect())
    time.sleep(DELAY)
    req = Request(url, headers={"User-Agent": "ModelLab-bounded-data-staging/1.0", "Accept":"text/plain"})
    with opener.open(req, timeout=30) as resp:
        if resp.headers.get_content_type() not in {"text/plain", "application/octet-stream"}:
            raise ValueError("Unexpected response content type")
        length = resp.headers.get("Content-Length")
        if length and int(length) > MAX_FILE:
            raise ValueError("Mirror file exceeds size limit")
        raw = resp.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Mirror file exceeds size limit")
    return raw


def get_doc(cache, record, network, downloader=fetch):
    item = record["id"]
    path = cache / f"{item}.txt"
    side = cache / f"{item}.json"
    if path.exists() and side.exists():
        raw = path.read_bytes()
        provenance = json.loads(side.read_text(encoding="utf-8"))
        if len(raw) > MAX_FILE or provenance.get("raw_sha256") != sha(raw) or provenance.get("url") not in urls(item):
            raise ValueError("Cached document failed integrity check")
        return raw, provenance["url"], False
    if not network:
        return None
    for url in urls(item):
        try:
            raw = downloader(url)
            if len(raw) > MAX_FILE:
                raise ValueError("Download exceeds size limit")
            clean(raw, "gutenberg")  # validate UTF-8, book markers, clean text
            if sum(p.stat().st_size for p in cache.glob("*.txt")) + len(raw) > MAX_CACHE:
                raise ValueError("Cache quota reached")
            atomic_write(path, raw)
            atomic_write(side, canonical_json({"url":url,"raw_sha256":sha(raw),"retrieved_utc":int(time.time())}))
            return raw, url, True
        except HTTPError as exc:
            if exc.code != 404:
                raise
    return None


def split_docs(docs):
    # Assign whole author groups, including related editions, to only one side.
    # Further cross-author work_group links are joined transitively.
    components = {}
    for d in docs:
        group = d["author"].strip().casefold()
        other = d.get("work_group")
        keys = {"author:" + group}
        if other:
            keys.add("work:" + other.strip().casefold())
        match = [k for k in components if keys & components[k][0]]
        rows = [d]
        for k in match:
            old_keys, old_docs = components.pop(k)
            keys |= old_keys
            rows += old_docs
        components[min(keys)] = keys, rows
    if len(components) < 2:
        raise ValueError("Need at least two independent author/work groups")
    order = sorted(components, key=lambda group: sha(("holdout-v1:" + group).encode()))
    count = max(1, round(len(order)*0.1))
    held = set(order[:count])
    train, val = [], []
    for group in order:
        target = val if group in held else train
        target.extend(components[group][1])
    return sorted(train, key=lambda d:d["id"]), sorted(val,key=lambda d:d["id"])


def build(root, catalog, limit, offline=False, downloader=fetch):
    staged = root / "data" / "candidates"
    cache = staged / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    records = approved_catalog(catalog)
    seen = set()
    docs, failures = [], []
    attempted = 0
    for record in records:
        item = record["id"]
        cached = (cache / f"{item}.txt").exists() and (cache / f"{item}.json").exists()
        missing = cache / f"{item}.missing.json"
        cooldown = False
        if not cached and missing.exists():
            unavailable = json.loads(missing.read_text(encoding="utf-8"))
            cooldown = time.time() - unavailable.get("checked_utc", 0) < 86400
        network = not offline and not cooldown and attempted < limit
        if not cached and network:
            attempted += 1
        try:
            result = get_doc(cache, record, network, downloader)
            if result is None:
                if network:
                    failures.append({"id":item,"reason":"unavailable"})
                    atomic_write(missing,canonical_json({"checked_utc":int(time.time())}))
                elif cooldown:
                    failures.append({"id":item,"reason":"unavailable; 24-hour cooldown"})
                continue
            raw, url, downloaded = result
            text = clean(raw, "gutenberg")
            normalized = re.sub(r"\s+", " ", text.casefold()).strip()
            norm_hash = sha(normalized.encode("utf-8"))
            if norm_hash in seen:
                failures.append({"id":item,"reason":"duplicate normalized document"})
                continue
            seen.add(norm_hash)
            data = text.encode("utf-8")
            docs.append({**record,"mirror_url":url,"raw_sha256":sha(raw),
                         "clean_sha256":sha(data),"normalized_sha256":norm_hash,
                         "bytes":len(data),"data":data})
        except HTTPError as exc:
            failures.append({"id":item,"reason":f"HTTP {exc.code}"})
            # Stop after access denied/throttled/service errors. Do not rotate proxies or hosts.
            if exc.code != 404:
                if not cached:
                    atomic_write(missing,canonical_json({"checked_utc":int(time.time()),"reason":f"HTTP {exc.code}"}))
                break
        except (OSError, ValueError) as exc:
            failures.append({"id":item,"reason":type(exc).__name__})
            if not cached:
                atomic_write(missing,canonical_json({"checked_utc":int(time.time()),"reason":type(exc).__name__}))
                break
    if len(docs) < 2:
        raise ValueError("Need at least two verified nonduplicate books")
    # Bound snapshot bytes without slicing any document across splits.
    bounded = []
    total = 0
    for d in docs:
        if total + d["bytes"] + 2 <= MAX_CORPUS:
            bounded.append(d)
            total += d["bytes"] + 2
    train, val = split_docs(bounded)
    train_bytes = b"\n\n".join(d["data"] for d in train)
    val_bytes = b"\n\n".join(d["data"] for d in val)
    data_id = sha((sha(train_bytes)+sha(val_bytes)).encode())
    # Trainer-compatible snapshot structure; candidate stays OUTSIDE active snapshots.
    def meta(doc, split):
        return {k:v for k,v in doc.items() if k!="data"} | {"split":split}
    manifest = {"id":data_id,"schema":1,"split_policy":"author/work-group-disjoint-v1",
                "catalog_sha256":sha(canonical_json(records)),"train_sha256":sha(train_bytes),
                "val_sha256":sha(val_bytes),"train_tokens":len(train_bytes),"val_tokens":len(val_bytes),
                "sources":[meta(d,"train") for d in train]+[meta(d,"validation") for d in val],
                "status":"candidate-not-approved-for-training-or-upload"}
    snaps = staged / "snapshots"
    snaps.mkdir(exist_ok=True)
    destination = snaps / data_id
    if destination.exists():
        if ((destination/"train.bin").read_bytes()!=train_bytes or
                (destination/"val.bin").read_bytes()!=val_bytes):
            raise ValueError("Existing candidate snapshot does not match its ID")
    else:
        if len([x for x in snaps.iterdir() if x.is_dir()]) >= MAX_SNAPSHOTS:
            raise ValueError("Candidate quota reached; operator review required")
        with tempfile.TemporaryDirectory(prefix="snapshot-",dir=staged) as temp:
            tmp=Path(temp)/data_id
            tmp.mkdir()
            atomic_write(tmp/"train.bin",train_bytes)
            atomic_write(tmp/"val.bin",val_bytes)
            atomic_write(tmp/"manifest.json",canonical_json(manifest))
            os.replace(tmp,destination)
    # No trainer or upload manifest modified. Human review before adopting a new snapshot.
    summary = {"dataset_id":data_id,"candidate":f"data/candidates/snapshots/{data_id}",
               "train_documents":len(train),"validation_documents":len(val),
               "train_bytes":len(train_bytes),"validation_bytes":len(val_bytes),
               "network_book_attempts":attempted,"catalog_records":len(records),"skipped":failures,
               "status":"staged-only"}
    atomic_write(staged/"latest.json",canonical_json(summary))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=Path,default=ROOT/"curated_sources.json")
    p.add_argument("--max-downloads",type=int,default=6)
    p.add_argument("--offline",action="store_true")
    p.add_argument("--watch",action="store_true",help="Continue every 30 minutes; at most four new books per iteration")
    p.add_argument("--interval",type=int,default=1800)
    a=p.parse_args()
    if a.interval < 1800:
        p.error("Watch interval must be at least 1800 seconds")
    if not 0 <= a.max_downloads <= MAX_DOWNLOADS:
        p.error("Maximum 0-20 new books per invocation")
    catalog=checked(a.catalog,ROOT)
    stage=ROOT/"data"/"candidates"
    stage.mkdir(parents=True,exist_ok=True)
    lock=stage/"curate.lock"
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Curator locked; confirm process stopped before clearing stale lock.")
    try:
        while True:
            try:
                result=build(ROOT,catalog,min(a.max_downloads,4) if a.watch else a.max_downloads,a.offline)
                print(json.dumps(result,indent=2),flush=True)
            except (OSError,ValueError) as exc:
                if not a.watch:
                    raise
                print("Candidate not ready or quota reached:",type(exc).__name__,flush=True)
            if not a.watch:
                break
            time.sleep(a.interval)
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    main()
