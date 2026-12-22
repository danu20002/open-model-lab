"""Read-only candidate corpus audit; no trainer, network, or raw text output."""
from pathlib import Path
import argparse,hashlib,json,os,re,time,tempfile
from resource_probe import ram_sample
ROOT=Path(__file__).resolve().parent
HEALTH=ROOT/".lab"/"health"
BASE=ROOT/"data"/"candidates"
OUTPUT=HEALTH/"data-audit.json"
LOCK=HEALTH/"data-audit.lock"
MIN_RAM=int(1.5*1024**3)
CAP=96*1024**2
DOC_MAX=8*1024**2
LINE_LIMIT=150_000
SUSPICIOUS=re.compile(rb"(?i)\b(?:[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}|AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----")
BOILERPLATE=re.compile(rb"(?i)project gutenberg|gutenberg\.org|full project gutenberg license|all rights reserved|terms of use")
def sha(b):return hashlib.sha256(b).hexdigest()
def read_json(p):
    if p.stat().st_size>512*1024: raise ValueError("metadata cap")
    return json.loads(p.read_text("utf-8"))
def write_report(data):
    HEALTH.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=HEALTH,delete=False) as f:
        tmp=Path(f.name)
        f.write(json.dumps(data,indent=2).encode())
        f.flush()
        os.fsync(f.fileno())
    try: os.replace(tmp,OUTPUT)
    finally: tmp.unlink(missing_ok=True)
def audit(snapshot):
    folder=BASE/"snapshots"/snapshot
    if not re.fullmatch(r"[0-9a-f]{64}",snapshot): raise ValueError("snapshot identity")
    manifest=read_json(folder/"manifest.json")
    sources=manifest["sources"]
    if manifest["id"]!=snapshot or not 1<len(sources)<=300 or manifest["split_policy"]!="author/work-group-disjoint-v1": raise ValueError("invalid manifest")
    if manifest["status"]!="candidate-not-approved-for-training-or-upload": raise ValueError("not staged candidate")
    ids=set(); fingerprints=set(); authors={"train":set(),"validation":set()}; groups={"train":set(),"validation":set()}
    for s in sources:
        if s["id"] in ids or s["normalized_sha256"] in fingerprints: raise ValueError("duplicate source")
        if s["license"]!="public-domain" or s["reviewed"] is not True or s["language"]!="en" or s["source_url"]!=f'https://www.gutenberg.org/ebooks/{s["id"]}' or s["death_year"]>1927: raise ValueError("unreviewed provenance")
        ids.add(s["id"]); fingerprints.add(s["normalized_sha256"])
        authors[s["split"]].add(s["author"].casefold().strip()); groups[s["split"]].add(s["work_group"])
    if authors["train"]&authors["validation"] or groups["train"]&groups["validation"]: raise ValueError("group overlap")
    all_bytes=sum((folder/name).stat().st_size for name in ("train.bin","val.bin"))
    if all_bytes>CAP: raise ValueError("corpus too large")
    result={}
    train_lines=set(); overlap=0
    for split,filename in (("train","train.bin"),("validation","val.bin")):
        p=folder/filename; digest=hashlib.sha256(); vocab=set(); lengths=[]; lines=set()
        count=dup=boiler=pii=nonempty=chars=eligible=0
        split_docs=[s for s in sources if s["split"]==split]
        with p.open("rb") as f:
            for i,s in enumerate(split_docs):
                if not 0<s["bytes"]<=DOC_MAX: raise ValueError("document cap")
                if i:
                    sep=f.read(2)
                    if sep!=b"\n\n": raise ValueError("source separator mismatch")
                    digest.update(sep);vocab.update(sep)
                raw=f.read(s["bytes"])
                if len(raw)!=s["bytes"] or sha(raw)!=s["clean_sha256"]: raise ValueError("document hash mismatch")
                text=raw.decode("utf-8")
                normalized=re.sub(r"\s+"," ",text.casefold()).strip()
                if sha(normalized.encode("utf-8"))!=s["normalized_sha256"]: raise ValueError("normalized hash mismatch")
                chars+=len(text)
                del text,normalized
                digest.update(raw);vocab.update(raw);lengths.append(len(raw))
                for line in raw.splitlines():
                    if not line.strip(): continue
                    nonempty+=1;boiler+=bool(BOILERPLATE.search(line));pii+=bool(SUSPICIOUS.search(line))
                    # Long normalized lines only (not chapter headings or blank lines).
                    if len(line)<60:continue
                    eligible+=1
                    h=hashlib.blake2b(b" ".join(line.lower().split()),digest_size=16).digest()
                    if h in lines: dup+=1
                    else:
                        if len(lines)>=LINE_LIMIT:raise ValueError("line audit cap")
                        lines.add(h)
                        if split=="validation" and h in train_lines:overlap+=1
                del raw
            if f.read(1):raise ValueError("unexpected bytes at end")
        key="train" if split=="train" else "val"
        if digest.hexdigest()!=manifest[key+"_sha256"] or p.stat().st_size!=manifest[key+"_tokens"]: raise ValueError("split manifest mismatch")
        result[split]={"documents":len(split_docs),"bytes":p.stat().st_size,"utf8_characters":chars,"byte_vocabulary_count":len(vocab),
          "document_bytes_min":min(lengths),"document_bytes_max":max(lengths),"document_bytes_mean":round(sum(lengths)/len(lengths),1),
          "nonempty_lines":nonempty,"long_lines_checked":eligible,"duplicate_long_line_occurrences":dup,
          "boilerplate_marker_lines":boiler,"possible_email_or_secret_marker_lines":pii,
          "sha256":digest.hexdigest()}
        if split=="train":train_lines=lines
    if sha((result["train"]["sha256"]+result["validation"]["sha256"]).encode())!=snapshot:raise ValueError("snapshot hash mismatch")
    return {"status":"verified-candidate-only","snapshot_id":snapshot,"audited_at":int(time.time()),
            "checked_at":int(time.time()),"source_count":len(sources),"whole_source_hashes_verified":True,
            "author_work_group_split_disjoint":True,"normalized_documents_unique":True,
            "overlapping_unique_long_lines":overlap,"splits":result,
            "review_note":"Marker counts are heuristic; not proof of privacy, rights, or contamination absence. No automatic activation."}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    HEALTH.mkdir(parents=True,exist_ok=True)
    try:
        with LOCK.open("x") as f:f.write(str(os.getpid()))
    except FileExistsError: raise SystemExit("Audit already running")
    try:
        previous=read_json(OUTPUT) if OUTPUT.exists() else {}
        while True:
            try:
                snapshot=read_json(BASE/"latest.json")["dataset_id"]
                mem=ram_sample()
                if previous.get("snapshot_id")==snapshot and previous.get("status")=="verified-candidate-only":
                    previous["checked_at"]=int(time.time())
                    previous["work_state"]="waiting-new-candidate"
                    write_report(previous)
                elif not mem or mem["available_bytes"]<MIN_RAM:
                    write_report({"status":"deferred-low-memory","checked_at":int(time.time()),"snapshot_id":snapshot,
                                  "available_memory_bytes":mem["available_bytes"] if mem else None})
                else:
                    previous=audit(snapshot);previous["work_state"]="audit-complete"
                    write_report(previous)
                    print(json.dumps(previous),flush=True)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                # No path or text in health report.
                write_report({"status":"audit-not-ready","error_type":type(exc).__name__,"checked_at":int(time.time())})
                if not args.watch:raise
            if not args.watch:return
            time.sleep(1800)
    finally:LOCK.unlink(missing_ok=True)
if __name__=="__main__":main()

