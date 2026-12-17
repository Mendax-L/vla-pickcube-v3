"""Linux process-tree telemetry for the server-side study (standard library only).

    child = subprocess.Popen(command)
    with host_window(child.pid, run_directory):
        child.wait()

The train process owns directory creation. Logs are spooled until it exits.
CPU percentages are core-equivalents (100 = one fully occupied logical CPU).
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def _read(path):
    try:
        return path.read_text(errors='replace').strip()
    except OSError:
        return ''


def _pairs(path):
    return dict(line.split(None, 1) for line in _read(path).splitlines()
                if len(line.split(None, 1)) == 2)


def _num(value):
    try:
        return int(str(value).split()[0])
    except (ValueError, IndexError):
        return None


def _cgroups(pid):
    """Resolve a unified cgroup through the monitor's visible mount namespace."""
    paths = [line[3:] for line in _read(Path(f'/proc/{pid}/cgroup')).splitlines()
             if line.startswith('0::/')]
    if not paths or '..' in Path(paths[0]).parts:
        return []
    for line in _read(Path('/proc/self/mountinfo')).splitlines():
        if ' - cgroup2 ' not in line:
            continue
        root, mount = (Path(p.replace(r'\040', ' ')) for p in line.split()[3:5])
        location = Path(paths[0])
        for prefix in (root, Path('/')):
            if not location.is_relative_to(prefix):
                continue
            folder = mount / location.relative_to(prefix)
            if not folder.is_dir():
                continue
            # Ancestors can impose tighter limits than the job's own cgroup.
            chain = [folder]
            while chain[-1] != mount:
                chain.append(chain[-1].parent)
            return chain
    return []


def _info(pid, interval):
    nodes = Path('/sys/devices/system/node')
    return dict(root_pid=pid, interval_s=interval, platform=sys.platform,
                cpu_nodes={p.name: _read(p/'cpulist') for p in nodes.glob('node[0-9]*')},
                cpu_count=os.cpu_count(), samples=0, skipped_process_samples=0,
                notes=[
                    'Empty fields indicate unavailable counters or a first observation.',
                    'CPU use is per logical core; 100 percent means one full core.',
                    'Thread context switches are host counters, not CUDA context switches.',
                    'RSS belongs to a process. Shared pages can appear in multiple processes.',
                    'CPU and memory node lists are allowed placement, not memory traffic.',
                    'Cgroup v2 level 0 is the observed job group, larger numbers are ancestors.',
                    'Cgroup counters may include other jobs. Do not sum levels.',
                    'Short lived workers and final partial intervals may be missed.'])


def _sample_cgroups(groups, stamp, writer, previous):
    for level, path in enumerate(groups):
        quota = _read(path/'cpu.max').split()
        cores = None
        if len(quota) == 2 and quota[0].isdigit() and _num(quota[1]):
            cores = round(int(quota[0])/int(quota[1]), 4)
        stat = _pairs(path/'cpu.stat')
        keys = ['usage_usec', 'nr_periods', 'nr_throttled', 'throttled_usec']
        counters = [_num(stat.get(k)) for k in keys]
        old = previous.get(level, [None]*len(keys))
        diff = [x-y if x is not None and y is not None and x >= y else None
                for x,y in zip(counters,old)]
        previous[level] = counters
        memory = _pairs(path/'memory.events')
        writer.writerow([*stamp,level,' '.join(quota),cores,
                         _read(path/'cpuset.cpus.effective'),_read(path/'cpuset.mems.effective'),
                         *counters,*diff,_read(path/'memory.current'),_read(path/'memory.peak'),
                         _read(path/'memory.max'),memory.get('oom_kill'),
                         _pairs(path/'memory.numa_stat').get('anon')])


def _stat(directory):
    # /proc/*/stat places the thread name in parentheses; names may contain spaces.
    fields = _read(directory/'stat').rpartition(')')[2].split()
    return fields if len(fields) >= 37 else None


def _observe(pid, stop, interval, info, writers):
    ticks = os.sysconf('SC_CLK_TCK')
    info['clock_ticks_s'] = ticks
    groups = _cgroups(pid)
    info['cgroup_v2_levels'] = len(groups)
    proc_log, thread_log, cg_log = writers
    previous, cg_previous = {}, {}
    start = time.monotonic()
    root_start = None
    while not stop.is_set():
        now = time.monotonic()
        root = _stat(Path(f'/proc/{pid}'))
        if not root or (root_start is not None and root_start != root[19]):
            break
        root_start = root[19]
        stamp = [datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                 round(now-start,6)]
        _sample_cgroups(groups,stamp,cg_log,cg_previous)
        current = {}

        def cpu(key,stat):
            total = int(stat[11])+int(stat[12])
            identity = (*key,stat[19])
            current[identity] = (now,total)
            if identity in previous:
                when,prior = previous[identity]
                return round(100*(total-prior)/ticks/(now-when),3)
            return None

        todo, visited = [pid], set()
        while todo and not stop.is_set():
            p = todo.pop()
            if p in visited:
                continue
            visited.add(p)
            folder = Path(f'/proc/{p}')
            stat = _stat(folder)
            status = _pairs(folder/'status')
            if not stat or not status:
                info['skipped_process_samples'] += 1
                continue
            proc_log.writerow([*stamp,p,stat[1],stat[19],status.get('Name:'),stat[0],
                               cpu((p,0),stat),stat[11],stat[12],_num(status.get('VmRSS:')),
                               _num(status.get('VmHWM:')),status.get('Threads:'),stat[36],
                               status.get('Cpus_allowed_list:'),status.get('Mems_allowed_list:')])
            try:
                tasks = list((folder/'task').iterdir())
            except OSError:
                continue
            for task in tasks:
                # PyTorch / multiprocessing can start children from any host thread.
                todo.extend(int(v) for v in _read(task/'children').split() if v.isdigit())
                s = _stat(task)
                t = _pairs(task/'status')
                if not s or not t:
                    continue
                thread_log.writerow([*stamp,p,task.name,s[19],t.get('Name:'),s[0],
                                     cpu((p,int(task.name)),s),s[36],t.get('Cpus_allowed_list:'),
                                     t.get('Mems_allowed_list:'),t.get('voluntary_ctxt_switches:'),
                                     t.get('nonvoluntary_ctxt_switches:')])
        previous = current
        info['samples'] += 1
        info['max_scan_s'] = max(info.get('max_scan_s',0),round(time.monotonic()-now,6))
        stop.wait(max(.01,interval-(time.monotonic()-now)))


_HEADERS = {
    'host_process.csv': 'pid ppid start_ticks name state cpu_core_pct user_ticks system_ticks '
                        'rss_kib peak_rss_kib threads last_cpu cpus_allowed mems_allowed',
    'host_threads.csv': 'pid tid start_ticks name state cpu_core_pct last_cpu cpus_allowed '
                        'mems_allowed voluntary_switches_total involuntary_switches_total',
    'host_cgroup.csv': 'level cpu_max quota_cores cpus_effective mems_effective usage_us '
                       'periods throttled_periods throttled_us delta_usage_us delta_periods '
                       'delta_throttled_periods delta_throttled_us memory_current_bytes '
                       'memory_peak_bytes memory_max_bytes oom_kill_total anon_numa_bytes',
}


@contextmanager
def host_window(pid, run, interval=1.0):
    """Monitor the train.py process and its descendants until the wrapped wait ends."""
    if interval <= 0:
        raise ValueError('host sample interval must be positive')
    directory = Path(run)
    stop = threading.Event()
    info = _info(pid,interval)
    streams = {}

    def monitor():
        try:
            if not sys.platform.startswith('linux'):
                info['error'] = 'host telemetry requires Linux procfs'
                return
            writers=[]
            for name,header in _HEADERS.items():
                f=tempfile.TemporaryFile(mode='w+',encoding='utf-8',newline='')
                streams[name]=f
                w=csv.writer(f)
                w.writerow(['timestamp_utc','elapsed_s',*header.split()])
                writers.append(w)
            _observe(pid,stop,interval,info,writers)
        except Exception as exc:
            info['error'] = str(exc)

    thread=threading.Thread(target=monitor,name='train-proc-monitor',daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        try:
            if directory.is_dir():
                (directory/'host_info.json').write_text(json.dumps(info,indent=2))
                for name,f in streams.items():
                    f.seek(0)
                    with (directory/name).open('w',encoding='utf-8',newline='') as out:
                        shutil.copyfileobj(f,out)
            else:
                warnings.warn('No training directory; host telemetry not written')
        except OSError as exc:
            warnings.warn(f'Failed to save host telemetry: {exc}')
        finally:
            for f in streams.values():
                f.close()
