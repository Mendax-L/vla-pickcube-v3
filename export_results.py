"""Collect only the documented server metrics. No policy weights or image data."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from dashboard_data import STAGES
from build_dashboard import render
from schedule_plot import preview
from trace_adapter import EVENT_FIELDS, FLOW_FIELDS, from_run

COMMON={'config.json','summary.json','timeline.csv','memory.json'}
HOST={'host_info.json','host_process.csv','host_threads.csv','host_cgroup.csv'}
TABLES={'protocol.json','measurements.csv','selected.json','comparison.json',
        'profile_plan.json','random.json','greedy.json','sa.json','ucb.json',
        'gpu.csv','windows.csv','monitor_errors.csv','excluded.json'}


def sanitize(x):
    if isinstance(x,dict):
        return {k:sanitize(v) for k,v in x.items()
                if not any(t in k.lower() for t in ('password','credential','api_key','secret','token'))}
    if isinstance(x,list):
        return [sanitize(v) for v in x]
    if isinstance(x,str) and x.startswith('/'):
        return '<local>/'+Path(x).name
    return x


def read_csv(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def bundle(root,out):
    warnings=[]
    chart_count=0
    files=set()
    def add(p):
        if not p.is_file() or not p.resolve().is_relative_to(root):
            warnings.append('Missing or external: '+str(p.relative_to(root)))
            return False
        files.add(p)
        return True

    split=root/'data/lerobot/split.csv'
    if add(split):
        rows=read_csv(split)
        if (len(rows)!=997 or len({r['episode_seed'] for r in rows})!=997 or
                sum(r['split']=='train' for r in rows)!=897 or sum(r['split']=='val' for r in rows)!=100):
            warnings.append('Invalid demonstration split')
    runs=root/'runs'
    if runs.is_symlink():
        raise ValueError('Expected a local runs directory')
    for name in ('topology.json','transfers.csv'):
        path=runs/'hardware'/name
        if add(path) and name=='transfers.csv':
            links=read_csv(path)
            if len(links)!=196 or any(r.get('status')!='ok' for r in links):
                warnings.append('Check failed or missing hardware transfers')
    preflight=runs/'preflight'
    if not preflight.is_symlink():
        for trial in sorted(preflight.glob('*')):
            if not trial.is_dir() or trial.is_symlink():
                continue
            for key in ('headroom.json','gpu.csv','windows.csv'):
                add(trial/key)
            for key in ('monitor_errors.csv','trial/config.json','trial/summary.json','trial/memory.json'):
                if (trial/key).is_file():
                    add(trial/key)
            if trial/'headroom.json' in files:
                if json.loads((trial/'headroom.json').read_text()).get('status')!='sampled_within_limit':
                    warnings.append('Review preflight: '+trial.name)
    manifest=runs/'manifest.json'
    meta={}
    if add(manifest):
        meta=json.loads(manifest.read_text())
        if meta.get('status')=='not_run' or not meta.get('model',{}).get('checkpoint_sha256'):
            warnings.append('Review the run manifest and checkpoint hash')
    planned=meta.get('planned_stages') or []
    if not planned:
        warnings.append('No planned stages registered. Check experiment scope.')
    for stage in STAGES:
        d=runs/stage
        if not d.is_dir() or d.is_symlink():
            if stage in planned:
                warnings.append('Stage unavailable: '+stage)
            continue
        ppo=stage.startswith('ppo_')
        expected_algorithm='ppo' if ppo else 'base' if stage=='rollout' else 'sac'
        if stage not in planned:
            warnings.append('Unplanned stage: '+stage)
        for name in ('measurements.csv','protocol.json','selected.json','comparison.json','windows.csv','gpu.csv'):
            add(d/name)
        if stage=='matrix':
            add(d/'profile_plan.json')
        if (d/'monitor_errors.csv').exists():
            warnings.append('Check telemetry gaps: '+stage)
        protocol=json.loads((d/'protocol.json').read_text()) if d/'protocol.json' in files else {}
        diagnostic=stage in ('diagnostic','ppo_diagnostic')
        if protocol.get('algorithm')!=expected_algorithm:
            warnings.append('Verify algorithm identity: '+stage)
        if ppo and any(protocol.get(k)!=v for k,v in (('epochs',4),('rollout_size',512),('envs',16))):
            warnings.append('Nonstandard PPO rollout or update budget: '+stage)
        if bool(protocol.get('diagnose'))!=diagnostic:
            warnings.append('Unexpected diagnostic mode: '+stage)
        for p in d.iterdir():
            if p.name in TABLES or (p.name.startswith('rates-') and p.suffix=='.json'):
                add(p)
            elif p.is_dir() and not p.is_symlink():
                for name in COMMON | {'rounds.csv' if ppo else 'trace.csv'}:
                    add(p/name)
                for name in HOST:
                    if not protocol.get('no_host_monitor') or (p/name).is_file():
                        add(p/name)
                if diagnostic or (p/'costs.csv').is_file():
                    add(p/'costs.csv')
                if p/'host_info.json' in files and json.loads((p/'host_info.json').read_text()).get('error'):
                    warnings.append('Check host telemetry: '+stage+'/'+p.name)
        if d/'measurements.csv' in files:
            for r in read_csv(d/'measurements.csv'):
                steps=512 if diagnostic else 8192
                updates=steps//64*4 if ppo else 96 if diagnostic else 0 if stage=='rollout' else 1792
                if (r['mode']!='vla' or int(r['transitions'])!=steps or r.get('algorithm')!=expected_algorithm
                        or int(r['updates'])!=updates):
                    warnings.append('Nonstandard workload: '+stage+'/'+r['tag'])
                if not (d/r['tag']/'summary.json').is_file():
                    warnings.append('Missing summary: '+stage+'/'+r['tag'])
    for phase,count,first in [('val',20,1000000),('test',100,2000000)]:
        folders=sorted(p for p in (runs/phase).glob('*') if p.is_dir())
        if not folders:
            warnings.append('No evaluations: '+phase)
        for d in folders:
            add(d/'summary.json')
            add(d/'config.json')
            if add(d/'episodes.csv'):
                actual=[int(r['seed']) for r in read_csv(d/'episodes.csv')]
                if actual!=list(range(first,first+count)):
                    warnings.append('Invalid evaluation seeds: '+phase+'/'+d.name)
    with ZipFile(out,'x',compression=ZIP_DEFLATED) as z:
        for p in sorted(files):
            name=p.relative_to(root).as_posix()
            if p.suffix=='.json':
                z.writestr(name,json.dumps(sanitize(json.loads(p.read_text())),indent=2,ensure_ascii=False))
            else:
                z.write(p,name)
            if p.name=='costs.csv' and (p.parent/'timeline.csv') in files:
                try:
                    events,flows=from_run(p.parent)
                    svg=preview(p.parent,events,flows)
                except (ValueError,OSError,KeyError,csv.Error) as exc:
                    warnings.append('Check timeline: '+name+' ('+type(exc).__name__+')')
                    continue
                prefix=p.parent.relative_to(root).as_posix()+'/chart/'
                z.writestr(prefix+'schedule.svg',svg)
                for label,fields,rows in [('events',EVENT_FIELDS,events),('flows',FLOW_FIELDS,flows)]:
                    f=io.StringIO(newline='')
                    writer=csv.DictWriter(f,fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                    z.writestr(prefix+label+'.csv',f.getvalue())
                chart_count+=3
        z.writestr('runs/dashboard.html',render(runs))
        z.writestr('export_check.json',json.dumps(dict(file_count=len(files)+chart_count+1,warnings=warnings),indent=2))
    print(out,len(files)+chart_count+1,'files;',len(warnings),'warnings')
    for w in warnings:
        print(w)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('vla-results.zip'))
    args=p.parse_args()
    bundle(args.root.resolve(),args.out)
