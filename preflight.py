"""One measured memory check per invocation. Never infer feasibility from a missing sample."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from dashboard_data import _rows, _number, _json, _time
from telemetry import window


def assess(folder, uuids, reserve_mib, code):
    """Record per-card process-window peaks including startup, with sample coverage."""
    rows=list(_rows(folder/'windows.csv'))
    if len(rows)!=1:
        raise ValueError('Expected one preflight window')
    w=rows[0]
    lo,hi=_time(w['start_utc']),_time(w['end_utc'])
    samples={u:[] for u in uuids}
    for r in _rows(folder/'gpu.csv'):
        t=_time(r.get('timestamp_utc'))
        used=_number(r.get('memory_used_mib'))
        total=_number(r.get('memory_total_mib'))
        u=r.get('gpu_uuid')
        if (u in samples and t is not None and lo<=t<=hi and
                used is not None and total is not None and 0<=used<=total and total>0):
            samples[u].append((t,used,total))
    result=[]
    for uid,points in samples.items():
        times=[lo,*sorted(p[0] for p in points),hi]
        gap=max(b-a for a,b in zip(times,times[1:]))
        result.append(dict(uuid=uid,samples=len(points),max_gap_s=round(gap,3),
                           peak_used_mib=max((p[1] for p in points),default=None),
                           min_free_mib=min((p[2]-p[1] for p in points),default=None)))
    summary=_json(folder/'trial/summary.json')
    start,end=_time(summary.get('app_start_utc')),_time(summary.get('app_end_utc'))
    for r in result:
        r['app_samples']=sum(1 for t,_,_ in samples[r['uuid']]
                             if start is not None and end is not None and start<=t<=end)
    if code:
        state='failed_review_log'
    elif any(r['min_free_mib'] is not None and r['min_free_mib']<reserve_mib for r in result):
        state='below_reserve_review'
    elif ((folder/'monitor_errors.csv').exists() or not summary.get('updates') or
          any(r['app_samples']<2 or r['max_gap_s']>2.5 for r in result)):
        state='incomplete_review'
    else:
        state='sampled_within_limit'
    return dict(status=state,exit_code=code,cards=result,minimum_free_mib=reserve_mib,
                seconds=hi-lo,updates=summary.get('updates'),episodes=summary.get('episodes'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--algorithm',required=True,choices=['ppo','sac'])
    p.add_argument('--layout',required=True,choices=['211','121','112'])
    p.add_argument('--groups',required=True,type=int,choices=[1,2,4])
    p.add_argument('--envs',required=True,type=int,choices=[8,16,32])
    p.add_argument('--limit',type=int,choices=[8,16,32])
    p.add_argument('--serial',action='store_true',help='test a split-serial candidate')
    p.add_argument('--reserve-mib',required=True,type=int)
    p.add_argument('--steps',default=2048,type=int)
    p.add_argument('--gpu-order',default='0123')
    p.add_argument('--image-transfer',choices=['fp32','uint8'],default='fp32')
    a=p.parse_args()
    ppo=a.algorithm=='ppo'
    if (ppo and (a.limit is not None or a.steps%512)) or (not ppo and a.limit is None):
        p.error('use whole 512-transition rounds for PPO and --limit for SAC only')
    uuids=[s.strip() for s in os.environ.get('VLA_GPU_UUIDS','').split(',')]
    if len(set(uuids))!=4 or len(uuids)!=4 or not all(u.startswith('GPU-') for u in uuids):
        p.error('Set VLA_GPU_UUIDS to the four assigned UUIDs first')
    if a.reserve_mib<0 or a.steps<256 or a.steps%a.envs or sorted(a.gpu_order)!=list('0123'):
        p.error('Check minimum reserve, workload alignment and GPU order')
    a.out.mkdir(parents=True,exist_ok=False)
    script='train_ppo.py' if ppo else 'train.py'
    cmd=[sys.executable,str(Path(__file__).with_name(script)),str(a.out/'trial'),
         '--mode','vla','--checkpoint',a.checkpoint,'--seed','42',
         '--steps',str(a.steps),'--layout',a.layout,'--groups',str(a.groups),
         '--envs',str(a.envs),'--gpu-order',a.gpu_order,
         '--image-transfer',a.image_transfer,'--batch','64']
    if ppo:
        cmd.extend(['--rollout-size','512','--epochs','4'])
    else:
        cmd.extend(['--algorithm','sac','--warmup','128','--limit',str(a.limit),'--utd','1/4'])
    pipeline=a.groups>1 and not a.serial
    if pipeline:
        cmd.append('--pipeline')
    with (a.out/'trial.log').open('w') as log:
        try:
            with window(a.out,'preflight','trial','vla'):
                code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True).returncode
        except subprocess.CalledProcessError as exc:
            code=exc.returncode
    report=assess(a.out,uuids,a.reserve_mib,code)
    report.update(algorithm=a.algorithm,point=[a.layout,a.groups,a.envs,a.limit],gpu_order=a.gpu_order,
                  matched_point=[a.layout,a.groups,2 if pipeline else 1],pipeline=pipeline,
                  steps=a.steps,image_transfer=a.image_transfer)
    (a.out/'headroom.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if code:
        raise SystemExit(code)
    if report['status']!='sampled_within_limit':
        raise SystemExit(2)


if __name__=='__main__':
    main()
