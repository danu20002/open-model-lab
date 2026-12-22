"""Bounded local resource telemetry. No automatic tuning or process control."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from checkpoint_sync import ROOT, write_state

GIB = 1024**3
MIN_INTERVAL = 60
RAM_RESERVE = 3*GIB
CPU_TARGET = 70.0


def cpu_sample():
    """Return aggregate total/idle jiffies or FILETIME units, not process data."""
    if os.name == "nt":
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetSystemTimes.argtypes=(ctypes.POINTER(wintypes.FILETIME),)*3
        kernel.GetSystemTimes.restype=wintypes.BOOL
        idle,kern,user=(wintypes.FILETIME() for _ in range(3))
        if not kernel.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kern),ctypes.byref(user)):
            return None
        value=lambda t:(t.dwHighDateTime<<32)|t.dwLowDateTime
        return value(kern)+value(user),value(idle)
    try:
        with Path("/proc/stat").open() as f:
            row=f.readline().split()
        if row[0]!="cpu":
            return None
        # Guest counters are already included in user/nice.
        vals=list(map(int,row[1:9]))
        return sum(vals),vals[3]+vals[4]
    except (OSError,ValueError,IndexError):
        return None


def cpu_percent(first,second):
    if first is None or second is None:
        return None
    delta=second[0]-first[0]
    idle=second[1]-first[1]
    if delta<=0 or not 0<=idle<=delta:
        return None
    return round(100*(delta-idle)/delta,1)


def ram_sample():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),
                      ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
                      ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
                      ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
                      ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
        mem=MEMORYSTATUSEX()
        mem.dwLength=ctypes.sizeof(mem)
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes=(ctypes.POINTER(MEMORYSTATUSEX),)
        kernel.GlobalMemoryStatusEx.restype=ctypes.c_int
        if kernel.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return {"total_bytes":int(mem.ullTotalPhys),"available_bytes":int(mem.ullAvailPhys)}
        return None
    try:
        values={}
        with Path("/proc/meminfo").open() as f:
            for line in f:
                key,rest=line.split(":",1)
                if key in {"MemTotal","MemAvailable"}:
                    number,unit=rest.split()
                    if unit!="kB":
                        return None
                    values[key]=int(number)*1024
        return {"total_bytes":values["MemTotal"],"available_bytes":values["MemAvailable"]}
    except (OSError,KeyError,ValueError):
        return None


def run_bounded(cmd):
    kwargs={"capture_output":True,"text":True,"timeout":8,"check":True}
    if os.name=="nt":
        kwargs["creationflags"]=getattr(subprocess,"CREATE_NO_WINDOW",0)
    return subprocess.run(cmd,**kwargs).stdout


def parse_nvidia(output):
    rows=[]
    try:
        for row in output.splitlines():
            if not row.strip():
                continue
            util,used,total=(float(s.strip()) for s in row.split(","))
            if not all(math.isfinite(x) for x in (util,used,total)) or not 0<=util<=100 or not 0<=used<=total or total<=0:
                return None
            rows.append({"utilization_percent":util,"vram_used_mib":used,"vram_total_mib":total})
    except ValueError:
        return None
    return {"status":"observed","source":"nvidia-smi","devices":rows} if rows else None


def gpu_sample(runner=run_bounded):
    executable=shutil.which("nvidia-smi")
    if executable:
        try:
            result=parse_nvidia(runner([executable,"--query-gpu=utilization.gpu,memory.used,memory.total",
                                        "--format=csv,noheader,nounits"]))
            if result:
                return result
        except (OSError,subprocess.SubprocessError):
            pass
    if os.name=="nt":
        # Only aggregate the highest observed engine sample. Do not return GPU engine
        # instance labels (they can contain PIDs) or claim the max is total GPU usage.
        script=r"$x=Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 1 -ErrorAction Stop; $m=($x.CounterSamples | Where-Object {$_.Status -eq 0} | Measure-Object -Property CookedValue -Maximum).Maximum; if ($null -eq $m) { exit 2 }; [Console]::WriteLine($m.ToString([Globalization.CultureInfo]::InvariantCulture))"
        try:
            executable=shutil.which("powershell.exe") or shutil.which("pwsh.exe")
            if executable:
                value=float(runner([executable,"-NoProfile","-NonInteractive","-Command",script]).strip())
                if math.isfinite(value) and 0<=value<=100:
                    return {"status":"observed","source":"windows_gpu_engine",
                            "highest_engine_percent":round(value,1),"overall_utilization_percent":None,
                            "vram_used_mib":None,"vram_total_mib":None}
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    return {"status":"unknown","source":None}


def recommendation(cpu,ram,gpu,logical):
    if ram is None or cpu is None or not logical:
        return {"status":"insufficient_telemetry","recommended_extra_cpu_threads":0,
                "reason":"Cannot safely estimate spare capacity"}
    available=ram["available_bytes"]
    if available<RAM_RESERVE:
        return {"status":"memory_constrained","recommended_extra_cpu_threads":0,
                "reason":"Reserve at least 3 GiB available RAM for system/application headroom"}
    if cpu>=CPU_TARGET:
        return {"status":"cpu_constrained","recommended_extra_cpu_threads":0,
                "reason":"Keep CPU utilization below planning target of 70 percent"}
    # Conservative planning estimate, not an instruction to change worker thread count.
    spare=max(0,min(logical-2,int(logical*(CPU_TARGET-cpu)/100)))
    return {"status":"limited_headroom" if spare==0 else "estimated_headroom",
            "recommended_extra_cpu_threads":spare,
            "reason":"Advisory only; verify sustained load and memory before future tuning"}


def probe(sampler=cpu_sample,memory=ram_sample,gpu=gpu_sample,sleep=time.sleep):
    first=sampler()
    sleep(1)
    cpu=cpu_percent(first,sampler())
    ram=memory()
    if ram is not None and not (0<=ram["available_bytes"]<=ram["total_bytes"] and ram["total_bytes"]>0):
        ram=None
    gpu_metrics=gpu()
    logical=os.cpu_count()
    return {"checked_at":int(time.time()),"cpu":{"status":"observed" if cpu is not None else "unknown",
            "utilization_percent":cpu,"logical_processors":logical},"memory":ram or {"status":"unknown"},
            "gpu":gpu_metrics,"recommendation":recommendation(cpu,ram,gpu_metrics,logical)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once",action="store_true")
    p.add_argument("--interval",type=int,default=60)
    a=p.parse_args()
    if a.interval<MIN_INTERVAL:
        p.error("Interval must be at least 60 seconds")
    out=ROOT/".lab"/"health"
    out.mkdir(parents=True,exist_ok=True)
    lock=out/"resources.lock"
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Resource probe locked; verify process stopped before clearing lock.")
    try:
        while True:
            result=probe()
            write_state(out/"resources.json",result)
            print("Resource observation:",result["recommendation"]["status"],flush=True)
            if a.once:
                return
            time.sleep(a.interval)
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    main()
