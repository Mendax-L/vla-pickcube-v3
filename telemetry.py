"""Per-trial GPU telemetry for the server. Only sample the four assigned UUIDs."""
import csv
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event, Thread
from time import monotonic


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def append(path,header,rows):
    with path.open('a',newline='') as f:
        w=csv.writer(f)
        if f.tell()==0:
            w.writerow(header.split(','))
        w.writerows(rows)


def monitor(root,stop,uuids):
    cmd=['nvidia-smi','-i',','.join(uuids),
         '--query-gpu=uuid,utilization.gpu,memory.used,memory.total,power.draw',
         '--format=csv,noheader,nounits']
    while not stop.is_set():
        t=monotonic()
        try:
            raw=subprocess.check_output(cmd,timeout=5,text=True,stderr=subprocess.STDOUT)
            rows=[[x.strip() for x in row] for row in csv.reader(raw.splitlines()) if row]
            if len(rows)!=4 or any(len(r)!=5 for r in rows) or {r[0] for r in rows}!=set(uuids):
                raise ValueError('Unexpected UUIDs or missing GPU data')
            stamp=utc()
            append(root/'gpu.csv','timestamp_utc,gpu_uuid,utilization_pct,memory_used_mib,memory_total_mib,power_w',
                   [[stamp]+r for r in rows])
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            append(root/'monitor_errors.csv','timestamp_utc,error',[[utc(),str(e)]])
            return
        stop.wait(max(0.,1.-(monotonic()-t)))


@contextmanager
def window(root,stage,tag,mode):
    uuids=[x.strip() for x in os.environ.get('VLA_GPU_UUIDS','').split(',') if x.strip()]
    stop=Event()
    worker=None
    if mode=='vla':
        if len(uuids)==len(set(uuids))==4 and all(x.startswith('GPU-') for x in uuids):
            worker=Thread(target=monitor,args=(root,stop,uuids),daemon=True)
            worker.start()
        else:
            append(root/'monitor_errors.csv','timestamp_utc,error',[[utc(),'Set VLA_GPU_UUIDS to four assigned GPU UUIDs']])
    start=utc()
    code=-1
    try:
        yield
        code=0
    except subprocess.CalledProcessError as e:
        code=e.returncode
        raise
    finally:
        end=utc()
        stop.set()
        if worker is not None:
            worker.join()
        append(root/'windows.csv','stage,tag,start_utc,end_utc,exit_code',[[stage,tag,start,end,code]])
