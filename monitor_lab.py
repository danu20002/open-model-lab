"""Independent, local-only ModelLab health monitor. No process repair or network."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import time
from checkpoint_sync import ROOT, write_state

MAX_JSON = 256 * 1024
EVENT_CAP = 200
MIN_INTERVAL = 60
MIN_GIB = 1024**3
CHECKPOINT_STALE = 180
BACKUP_STALE = 45 * 60
QUALITY_STALE = 25 * 60
CURATOR_STALE = 45 * 60


def pid_status(pid):
    """Query only the positive PID read from the identified lock; never terminate."""
    if type(pid) is not int or not 1 <= pid <= 2**31-1:
        return "unknown"
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return "alive"
        except ProcessLookupError:
            return "dead"
        except (PermissionError, OSError):
            return "unknown"
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE,wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    # Query-limited information + synchronize only; no terminate/control rights.
    handle = kernel.OpenProcess(0x1000 | 0x00100000, False, pid)
    if not handle:
        return "dead" if ctypes.get_last_error() == 87 else "unknown"
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            return "unknown"
        wait = kernel.WaitForSingleObject(handle, 0)
        if wait == 0:
            return "dead"
        if wait == 0x102 and code.value == 259:
            return "alive"
        return "unknown"
    finally:
        kernel.CloseHandle(handle)


def safe_path(root, path):
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Outside ModelLab")
    return path


def read_json(root, path):
    try:
        safe_path(root,path)
        if path.stat().st_size > MAX_JSON:
            return None
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result,dict) else None
    except (OSError,ValueError):
        return None


def mtime(root,path):
    try:
        return safe_path(root,path).stat().st_mtime
    except (OSError,ValueError):
        return None


def lock_state(root,path,now,check_pid=pid_status):
    modified = mtime(root,path)
    if modified is None:
        return {"status":"offline_or_no_lock","age_seconds":None}
    age = max(0,now-modified)
    try:
        if path.stat().st_size > 64:
            raise ValueError("Unexpected lock")
        pid = int(path.read_text(encoding="utf-8").strip())
        if not 1 <= pid <= 2**31-1:
            raise ValueError("Invalid PID")
    except (OSError,ValueError):
        return {"status":"unknown","age_seconds":round(age)}
    live=check_pid(pid)
    # A positive PID proves liveness only, not process identity (PID reuse possible).
    status={"alive":"pid_alive_unverified_owner","dead":"stale_lock","unknown":"unknown"}.get(live,"unknown")
    return {"status":status,"pid":pid,"age_seconds":round(age)}


def quota(root,directory,pattern,max_count,max_bytes):
    try:
        safe_path(root,directory)
        if not directory.is_dir():
            return {"status":"unknown"}
        files=[p for p in directory.glob(pattern) if safe_path(root,p).is_file()]
        size=sum(p.stat().st_size for p in files)
        return {"count":len(files),"bytes":size,"max_count":max_count,"max_bytes":max_bytes,
                "status":"quota_reached" if len(files)>=max_count or size>=max_bytes else "within_observed_quota"}
    except (OSError,ValueError):
        return {"status":"unknown"}


def latest_quality(root):
    directory=root/".lab"/"quality"
    records=[]
    try:
        for group in sorted(directory.glob("*"))[:100]:
            for name in ("latest","best"):
                data=read_json(root,group/(name+".json"))
                if data and type(data.get("step")) is int and isinstance(data.get("validation_loss"),(int,float)):
                    records.append({"group":group.name[:64],"kind":name,"step":data["step"],
                                    "validation_loss":data["validation_loss"],
                                    "perplexity":data.get("perplexity"),"accuracy":data.get("accuracy"),
                                    "dataset_id":str(data.get("dataset_id",""))[:64]})
    except OSError:
        return []
    return records


def health(root,now=None,check_pid=pid_status,disk_usage=shutil.disk_usage):
    now=time.time() if now is None else now
    paths={"trainer":root/"gpt-run"/"running.lock",
           "backup":root/".lab"/"checkpoint-backups"/"sync.lock",
           "quality":root/".lab"/"quality"/"quality.lock",
           "publisher":root/".lab"/"quality"/"publish.lock",
           "curator":root/"data"/"candidates"/"curate.lock"}
    workers={key:lock_state(root,path,now,check_pid) for key,path in paths.items()}
    observed=lambda key:workers[key]["status"]=="pid_alive_unverified_owner"
    issues=[]
    for name,state in workers.items():
        if state["status"]=="stale_lock":
            issues.append(name+":stale_lock")
        elif state["status"]=="unknown":
            issues.append(name+":liveness_unknown")
    checkpoint=root/"gpt-run"/"latest.pt"
    stamp=mtime(root,checkpoint)
    checkpoint_age=round(max(0,now-stamp)) if stamp is not None else None
    if observed("trainer") and (checkpoint_age is None or checkpoint_age>CHECKPOINT_STALE) and workers["trainer"]["age_seconds"]>CHECKPOINT_STALE:
        issues.append("trainer:checkpoint_not_fresh")
    backups=root/".lab"/"checkpoint-backups"
    backup_state=read_json(root,backups/"state.json")
    backup_files=quota(root,backups,"*.zip",12,2*MIN_GIB)
    newest=None
    try:
        stamps=[mtime(root,p) for p in backups.glob("*.zip")]
        newest=max((v for v in stamps if v is not None),default=None)
    except OSError:
        pass
    backup_age=round(max(0,now-newest)) if newest is not None else None
    if observed("backup") and workers["backup"]["age_seconds"]>BACKUP_STALE:
        if backup_age is None or (observed("trainer") and stamp is not None and stamp-newest>BACKUP_STALE):
            issues.append("backup:checkpoint_backup_lag")
        sample=(backup_state or {}).get("last_sample")
        if not isinstance(sample,(int,float)) or now-sample>BACKUP_STALE:
            issues.append("backup:no_recent_sample")
    quality_state=read_json(root,root/".lab"/"quality"/"state.json")
    if observed("quality") and workers["quality"]["age_seconds"]>QUALITY_STALE:
        poll=(quality_state or {}).get("last_poll")
        if not isinstance(poll,(int,float)) or now-poll>QUALITY_STALE:
            issues.append("quality:no_recent_poll")
    if observed("quality") and newest is not None and now-newest>QUALITY_STALE:
        checked_names=(quality_state or {}).get("checked",[])
        portable=[p for p in backups.glob("*-portable.zip") if mtime(root,p)==newest]
        if portable and (not isinstance(checked_names,list) or any(p.name not in checked_names for p in portable)):
            issues.append("quality:newest_portable_not_evaluated")
    candidate=root/"data"/"candidates"
    candidate_summary=read_json(root,candidate/"latest.json")
    candidate_stamp=mtime(root,candidate/"latest.json")
    if observed("curator") and workers["curator"]["age_seconds"]>CURATOR_STALE and (
            candidate_stamp is None or now-candidate_stamp>CURATOR_STALE):
        issues.append("curator:no_recent_candidate")
    cache=quota(root,candidate/"cache","*.txt",300,512*1024**2)
    try:
        snap_dir=safe_path(root,candidate/"snapshots")
        snapshots=sum(1 for p in snap_dir.glob("*") if safe_path(root,p).is_dir())
    except (ValueError,OSError):
        snapshots=None
    try:
        disk=disk_usage(root)
        disk_status="low" if disk.free<MIN_GIB or disk.free/disk.total<0.05 else "sufficient_observed"
        disk_info={"status":disk_status,"free_bytes":disk.free,"total_bytes":disk.total}
    except (OSError,ValueError,ZeroDivisionError):
        disk_info={"status":"unknown"}
    for label,q in (("backup",backup_files),("candidate-cache",cache)):
        if q["status"]=="quota_reached":
            issues.append(label+":quota_reached")
    if snapshots is not None and snapshots>=8:
        issues.append("candidate-snapshots:quota_reached")
    if disk_info["status"]=="low":
        issues.append("disk:low_space")
    quality=latest_quality(root)
    evaluated=max((r["step"] for r in quality if r["kind"]=="latest"),default=None)
    # No Torch checkpoint deserialization and no remote/API calls.
    overall="attention" if issues else "observed_only" if any(observed(k) for k in workers) else "offline_or_unknown"
    return {"checked_at":int(now),"status":overall,"workers":workers,"issues":sorted(issues),
            "checkpoint":{"mtime":stamp,"age_seconds":checkpoint_age,"step":None,
                          "latest_observed_evaluated_step":evaluated},
            "backup":{"latest_zip_mtime":newest,"age_seconds":backup_age,"quota":backup_files,
                      "last_sample":(backup_state or {}).get("last_sample"),
                      "last_attempt":(backup_state or {}).get("last_attempt"),
                      "recorded_upload_count":len((backup_state or {}).get("uploaded",{})) if isinstance((backup_state or {}).get("uploaded"),dict) else None},
            "quality":{"last_poll":(quality_state or {}).get("last_poll"),"records":quality},
            "publisher":{"remote_status":"not_checked"},
            "curator":{"cache_quota":cache,"snapshot_count":snapshots,"latest_candidate_mtime":candidate_stamp,
                       "candidate":{k:candidate_summary.get(k) for k in ("dataset_id","train_documents","validation_documents",
                                     "train_bytes","validation_bytes","status")} if candidate_summary else None},
            "disk":disk_info}


def persist(root,result):
    out=root/".lab"/"health"
    out.mkdir(parents=True,exist_ok=True)
    output=out/"latest.json"
    previous=read_json(root,output)
    signature=lambda value: (value.get("status"),value.get("issues"),
                             {k:v["status"] for k,v in value.get("workers",{}).items()})
    if previous is None or signature(previous)!=signature(result):
        journal=out/"events.json"
        entries=(read_json(root,journal) or {}).get("events",[])
        if not isinstance(entries,list):
            entries=[]
        entries.append({"checked_at":result["checked_at"],"status":result["status"],
                        "issues":result["issues"],"workers":signature(result)[2]})
        write_state(journal,{"events":entries[-EVENT_CAP:]})
    write_state(output,result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once",action="store_true")
    p.add_argument("--interval",type=int,default=60)
    a=p.parse_args()
    if a.interval<MIN_INTERVAL:
        p.error("Monitor interval must be at least 60 seconds")
    out=ROOT/".lab"/"health"
    out.mkdir(parents=True,exist_ok=True)
    lock=out/"monitor.lock"
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Monitor locked; confirm process stopped before clearing stale lock.")
    try:
        while True:
            result=health(ROOT)
            persist(ROOT,result)
            print("ModelLab:",result["status"],"issues:",len(result["issues"]),flush=True)
            if a.once:
                return
            time.sleep(a.interval)
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    main()
