"""Read-only, per-run views of the server diagnostics. No PyTorch or GPU needed."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import median


STAGES = ('rollout','closed','matrix','tune','diagnostic','io','topology',
          'cpu_small','cpu_full')
STAGES += tuple('ppo_'+name for name in STAGES if name!='rollout')
ROUND_FIELDS = ('round behavior_version published_version transitions total_transitions '
                'updates total_updates episodes successes reward_sum collect_s sim_wait_s '
                'gae_s update_s sync_s round_s pi_loss value_loss approx_kl clip_fraction').split()
SUMMARY = set(('tag seed algorithm policy_regime rollout_size epochs rounds sync_s gae_s '
               'process_s mode layout groups diagnose image_transfer gpu_order '
               'app_start_utc app_end_utc pipeline envs limit evaluation transitions updates '
               'seconds rate updates_s host_overlap p95_collect_ms reset_extra_per_step '
               'queue_wait_s train_s high_triggers p95_version_gap completed successes').split())
SAMPLE_KEYS = ('cores','hot_pct','vol_s','invol_s','throttle_pct','util_pct','used_mib')


def _rows(path):
    if path.is_symlink():
        return
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)
    except (OSError,UnicodeError,csv.Error):
        return


def _json(path):
    try:
        if not path.is_symlink():
            result=json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(result,dict):
                return result
    except (OSError,ValueError):
        pass
    return {}


def _number(v):
    try:
        x=float(v)
        if math.isfinite(x):
            return int(x) if x.is_integer() else x
    except (TypeError,ValueError,OverflowError):
        pass
    return None


def _time(value):
    if not isinstance(value,str):
        return None
    try:
        dt=datetime.fromisoformat(value.replace('Z','+00:00'))
        if dt.tzinfo is not None:
            return dt.timestamp()
    except (OSError,ValueError,OverflowError):
        pass
    return None


def _label(value):
    return value if isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9_:+.\-]{1,128}',value) else ''


def _mean(values):
    present=[x for x in values if x is not None]
    return sum(present)/len(present) if present else None


def _memory(run):
    # These peaks include startup and may occur at different times. Never add them.
    rows=_json(run/'memory.json').get('process_devices')
    if not isinstance(rows,list):
        return []
    result=[]
    for row in rows:
        if isinstance(row,dict):
            fields={key:_number(row.get(key)) for key in
                    ('pid','group','total_bytes','allocated_bytes','reserved_bytes',
                     'peak_allocated_bytes','peak_reserved_bytes')}
            fields.update({key:_label(row.get(key)) for key in ('role','device','uuid')})
            result.append(fields)
    return result


def _costs(run):
    # Negative start offsets are valid for startup phases; durations must be nonnegative.
    phase_ms=defaultdict(list)
    device_ms=defaultdict(lambda:defaultdict(list))
    items={}
    payload={}
    for row in _rows(run/'costs.csv'):
        phase=_label(row.get('phase'))
        dt=_number(row.get('elapsed_ms'))
        if not phase or dt is None or dt<0:
            continue
        phase_ms[phase].append(dt)
        b=_number(row.get('payload_bytes'))
        if b is not None:
            payload[phase]=payload.get(phase,0)+b
        # A span synchronizing multiple devices is one event. Keep its composite
        # label (e.g. cuda:2+cuda:3) instead of crediting each card with all work.
        device=_label(row.get('device'))
        if device:
            device_ms[phase][device].append(dt)
            n=_number(row.get('items'))
            total=items.get((phase,device),0)
            # Do not divide a partial item count by the full measured duration.
            items[phase,device]=(total+n if total is not None and n is not None and n>=0 else None)

    def stats(values):
        values.sort()
        return dict(n=len(values),p50=median(values),p95=values[math.ceil(.95*len(values))-1])

    result=[]
    for phase,v in phase_ms.items():
        devices=[]
        for device,times in sorted(device_ms[phase].items()):
            # Per-event service rate, not end-to-end throughput of overlapping workers.
            elapsed=sum(times)
            total=items[phase,device]
            rate=1000*total/elapsed if elapsed>0 and total is not None else None
            devices.append(dict(device=device,items_s=rate,**stats(times)))
        result.append(dict(phase=phase,bytes=payload.get(phase),devices=devices,**stats(v)))
    return sorted(result,key=lambda row:-row['p95'])


def _timeline(run):
    events=[]
    for row in _rows(run/'timeline.csv'):
        start,end=_number(row.get('start_s')),_number(row.get('end_s'))
        label=_label(row.get('stage'))
        if not label or start is None or end is None or end<start:
            continue
        events.append(dict(stage=label,group=_number(row.get('group')),start_s=start,
                           end_s=end,cycle=_number(row.get('cycle'))))
    # Producers already sort by event start time. Preserve a contiguous sample.
    left=max(0,(len(events)-80)//2)
    return events[left:left+80]


def _host(run,lo,hi):
    samples=defaultdict(dict)
    def window(name):
        for row in _rows(run/name):
            t=_time(row.get('timestamp_utc'))
            if t is not None and lo<=t<=hi:
                yield t,row

    for t,row in window('host_process.csv'):
        cpu=_number(row.get('cpu_core_pct'))
        if cpu is not None:
            point=samples[t]
            point['cores']=point.get('cores',0)+cpu/100

    previous={}
    for t,row in window('host_threads.csv'):
        point=samples[t]
        cpu=_number(row.get('cpu_core_pct'))
        if cpu is not None:
            point['hot_pct']=max(cpu,point.get('hot_pct',0))
        # Thread identity includes the start tick to guard against TID reuse.
        key=(row.get('pid'),row.get('tid'),row.get('start_ticks'))
        if not key[0] or not key[1]:
            continue
        for source,dest in [('voluntary_switches_total','vol_s'),
                            ('involuntary_switches_total','invol_s')]:
            value=_number(row.get(source))
            if value is None:
                continue
            last=previous.get((key,dest))
            if last and t>last[0] and value>=last[1]:
                point[dest]=point.get(dest,0)+(value-last[1])/(t-last[0])
            previous[key,dest]=(t,value)

    for t,row in window('host_cgroup.csv'):
        if row.get('level')!='0':
            continue
        periods=_number(row.get('delta_periods'))
        throttled=_number(row.get('delta_throttled_periods'))
        if periods and periods>0 and throttled is not None:
            samples[t]['throttle_pct']=100*throttled/periods
    return samples


def _gpu(rows):
    by_card=defaultdict(list)
    by_time=defaultdict(list)
    for t,row in rows:
        uuid=_label(row.get('gpu_uuid'))
        if uuid:
            values={k:_number(row.get(k)) for k in
                    ('memory_used_mib','memory_total_mib','utilization_pct','power_w')}
            by_card[uuid].append(values)
            by_time[t].append(values)
    def peak(records,key):
        return max((v[key] for v in records if v[key] is not None),default=None)
    def avg(records,key):
        return _mean(v[key] for v in records)
    cards=[dict(uuid=uuid,samples=len(v),used_mib=peak(v,'memory_used_mib'),total_mib=peak(v,'memory_total_mib'),
                util_pct=avg(v,'utilization_pct'),power_w=avg(v,'power_w'))
           for uuid,v in sorted(by_card.items())]
    return cards,{t:dict(util_pct=avg(v,'utilization_pct'),used_mib=peak(v,'memory_used_mib'))
                  for t,v in by_time.items()}


def _samples(run,summary,all_gpu,times,*,full_series=False):
    fallback=_json(run/'summary.json')
    lo,hi=(_time(summary.get(k) or fallback.get(k)) for k in ('app_start_utc','app_end_utc'))
    if lo is None or hi is None or hi<=lo:
        # Never substitute a process window (includes model load and shutdown).
        return [],[]
    cards,gpu=_gpu(all_gpu[bisect_left(times,lo):bisect_right(times,hi)])
    merged=_host(run,lo,hi)
    host_times=sorted(merged)
    matched=set()
    for t,sample in gpu.items():
        idx=bisect_left(host_times,t)
        candidates=[x for x in host_times[max(0,idx-1):idx+1]
                    if abs(t-x)<=.6 and x not in matched]
        at=min(candidates,key=lambda x:abs(t-x)) if candidates else t
        matched.add(at)
        merged[at].update(sample)
    points=sorted(merged)
    if not full_series and len(points)>200:
        points=[points[round(i*(len(points)-1)/199)] for i in range(200)]
    return cards,[dict(t=round(t-lo,6),**{k:merged[t].get(k) for k in SAMPLE_KEYS}) for t in points]


def collect(root: Path, *,full_series=False) -> dict:
    """Collect only recognized measurements; neither raw thread names nor paths leave this module."""
    result=[]
    for name in STAGES:
        stage=Path(root)/name
        if stage.is_symlink() or not stage.is_dir():
            continue
        gpu=[]
        for row in _rows(stage/'gpu.csv'):
            t=_time(row.get('timestamp_utc'))
            if t is not None:
                gpu.append((t,row))
        gpu.sort(key=lambda pair:pair[0])
        times=[t for t,_ in gpu]
        for row in _rows(stage/'measurements.csv'):
            tag=_label(row.get('tag'))
            if not tag or tag in ('.','..') or (stage/tag).is_symlink():
                continue
            run=stage/tag
            summary={k:v for k,v in row.items() if k in SUMMARY and isinstance(v,str)}
            expected='ppo' if name.startswith('ppo_') else 'base' if name=='rollout' else 'sac'
            if summary.setdefault('algorithm',expected)!=expected:
                raise ValueError(f'Wrong algorithm directory for {name}/{tag}')
            rounds=[{k:_number(r.get(k)) for k in ROUND_FIELDS} for r in _rows(run/'rounds.csv')]
            cards,series=_samples(run,summary,gpu,times,full_series=full_series)
            result.append(dict(stage=name,summary=summary,gpus=cards,memory=_memory(run),
                               rounds=rounds,series=series,costs=_costs(run),timeline=_timeline(run)))
    return {'runs':result}
