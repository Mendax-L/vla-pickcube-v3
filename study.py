"""Compare schedules within one named workload. Never pool different RL algorithms."""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter
from optimize import select,space
from telemetry import window


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def p95(values):
    values=sorted(values)
    return values[math.ceil(.95*len(values))-1]


def check_rounds(rows, n, size, epochs, batch):
    """Each round consumes exactly one frozen behavior version."""
    if not rows or size%batch or n%size or len(rows)!=n//size:
        raise ValueError('PPO trajectory count or batch alignment mismatch')
    per_round=size//batch*epochs
    for i,row in enumerate(rows):
        values=(i,i+1,size,(i+1)*size,per_round,(i+1)*per_round)
        keys=('behavior_version','published_version','transitions','total_transitions','updates','total_updates')
        if tuple(int(row[k]) for k in keys)!=values:
            raise ValueError(f'PPO accounting or version discontinuity at round {i}')
    return len(rows)*per_round


def matched_space(layouts,max_groups):
    # Keep E and rollout horizon fixed. 1=serial, 2=pipelined (always K>1).
    return [(layout,k,schedule) for layout in layouts for k in (1,2,4)
            if k<=max_groups for schedule in ((1,) if k==1 else (1,2))]


def summarize(run):
    cfg=json.loads((run/'config.json').read_text())
    stat=json.loads((run/'summary.json').read_text())
    events=read_csv(run/'timeline.csv')
    n=cfg['steps']
    algorithm=stat.get('algorithm','base' if cfg.get('base_only') else 'sac')
    if algorithm=='ppo':
        rounds=read_csv(run/'rounds.csv')
        expected=check_rounds(rounds,n,cfg['rollout_size'],cfg['epochs'],cfg['batch'])
        details=dict(policy_regime='on_policy',rollout_size=cfg['rollout_size'],epochs=cfg['epochs'],
                     rounds=len(rounds),train_s=sum(float(x['update_s']) for x in rounds),
                     sync_s=sum(float(x['sync_s']) for x in rounds),
                     gae_s=sum(float(x['gae_s']) for x in rounds))
    else:
        trace=read_csv(run/'trace.csv')
        final=trace[-1]
        expected=0 if stat['evaluation'] else int((n-cfg['warmup'])*Fraction(cfg['utd']))
        if int(final['pending']) or int(final['inserted'])!=n:
            raise RuntimeError(f'workload accounting failed: {run}')
        details=dict(policy_regime='off_policy' if not stat['evaluation'] else 'inference_only',
            limit=cfg['limit'],queue_wait_s=float(final['wait_s']),train_s=float(final['train_s']),
            high_triggers=sum(int(x['high_trigger']) for x in trace),
            p95_version_gap=p95([int(x['policy_version'])-int(x['behavior_version']) for x in trace]))
    if stat['updates']!=expected:
        raise RuntimeError(f'workload accounting failed: {run}')
    reset=sum(int(e['batch']) for e in events if e['stage']=='reset_infer')
    spans={}
    for e in events:
        if e['stage'] not in ('step','infer','reset_infer'):
            continue
        spans.setdefault(int(e['cycle']),[]).extend((float(e['start_s']),float(e['end_s'])))
    elapsed=[max(times)-min(times) for times in spans.values()]
    return dict(mode=cfg['mode'],layout=cfg['layout'],groups=cfg['groups'],
        diagnose=cfg.get('diagnose',False),image_transfer=cfg.get('image_transfer','fp32'),
        gpu_order=cfg.get('gpu_order','0123'),app_start_utc=stat.get('app_start_utc',''),
        app_end_utc=stat.get('app_end_utc',''),
        algorithm=algorithm,pipeline=cfg['pipeline'],envs=cfg['envs'],evaluation=stat.get('evaluation',False),
        transitions=n,updates=expected,seconds=stat['seconds'],rate=n/stat['seconds'],
        updates_s=expected/stat['seconds'],host_overlap=stat['rollout_overlap_fraction'],
        p95_collect_ms=1000*p95(elapsed),reset_extra_per_step=reset/n,
        completed=stat['episodes'],successes=stat['successes'],**details)


def describe(a):
    if a.mode=='toy':
        layouts=['111']
    else:
        layouts=['211','121','112'] if a.stage in ('placement','tune') else [a.layout]
    design={}
    for layout in layouts:
        for tag,k,pipe in [('whole',1,False),('split',2,False),('pipe',2,True)]:
            design[layout+'-'+tag]=(layout,k,a.envs,a.limit,pipe)
    return layouts,design


def paired(rates,ref):
    result={}
    for name,values in rates.items():
        ratios=[100*(v/b-1) for v,b in zip(values,rates[ref],strict=True)]
        result[name]=dict(mean_rate=statistics.mean(values),reference=ref,
            paired_gain_pct=ratios,mean_gain_pct=statistics.mean(ratios),
            sd_gain_pct=statistics.stdev(ratios) if len(ratios)>1 else None)
    return result


def main(argv=None, *, campaign=None):
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['rollout','closed','placement','tune','io','topology'])
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['toy','vla'],default='toy')
    p.add_argument('--algorithm',choices=['sac','ppo'],help='required for any VLA learning run')
    p.add_argument('--grid',choices=['matched','sac-expanded'])
    p.add_argument('--rollout-size',type=int)
    p.add_argument('--epochs',type=int)
    p.add_argument('--checkpoint')
    p.add_argument('--layout',choices=['211','121','112'],default='121')
    p.add_argument('--envs',type=int,default=16)
    p.add_argument('--limit',type=int)
    p.add_argument('--diagnose',action='store_true',help='synchronized diagnostic; exclude from speed claims')
    p.add_argument('--image-transfer',choices=['fp32','uint8'],default='fp32')
    p.add_argument('--gpu-order',default='0123',help='permutation of four job-visible device indices')
    p.add_argument('--compare-order',help='second permutation for topology study')
    p.add_argument('--no-host-monitor',action='store_true')
    p.add_argument('--exclude',type=Path,help='JSON list of infeasible points in the chosen grid')
    p.add_argument('--steps',type=int,default=1024)
    p.add_argument('--warmup',type=int)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--budget',type=int,default=8)
    p.add_argument('--max-groups',choices=[2,4],type=int,default=2)
    p.add_argument('--seed',type=int,default=42,help='tuning seed, not a validation seed')
    p.add_argument('--plan',action='store_true')
    a=p.parse_args(argv)
    if a.stage=='rollout':
        if a.algorithm:
            p.error('rollout is a shared inference-only control, omit --algorithm')
        a.algorithm='base'
    elif not a.algorithm:
        if a.mode=='vla':
            p.error('specify --algorithm ppo or --algorithm sac; see POLICY.md')
        a.algorithm='sac'  # preserve existing CPU-only software tests
    ppo=a.algorithm=='ppo'
    if a.grid and a.stage!='tune':
        p.error('--grid applies only to tune')
    if a.stage=='tune':
        a.grid=a.grid or ('matched' if ppo else 'sac-expanded')
    if ppo:
        if a.limit is not None or a.warmup is not None or a.grid=='sac-expanded':
            p.error('PPO has no replay warmup, update debt or SAC grid')
        if a.rollout_size is None:
            a.rollout_size=512
        if a.epochs is None:
            a.epochs=4
        if (a.epochs<1 or a.rollout_size<64 or a.rollout_size%64 or a.steps%a.rollout_size
                or a.envs<1 or a.rollout_size%a.envs):
            p.error('PPO requires full rounds divisible by E and global batch 64')
    else:
        if a.rollout_size is not None or a.epochs is not None:
            p.error('PPO round parameters only apply to --algorithm ppo')
        a.limit=16 if a.limit is None else a.limit
        a.warmup=128 if a.warmup is None else a.warmup
    matched=a.grid=='matched'
    if matched and a.envs%(a.max_groups*(2 if a.mode=='vla' else 1)):
        p.error('each group must split evenly across its assigned cards')
    if a.mode=='vla' and not a.checkpoint and not a.plan:
        p.error('pass --checkpoint')
    if sorted(a.gpu_order)!=list('0123'):
        p.error('gpu-order must permute 0123')
    if a.stage=='topology' and (sorted(a.compare_order or '')!=list('0123') or a.compare_order==a.gpu_order):
        p.error('supply a different --compare-order for topology')
    if a.mode=='toy' and (a.diagnose or a.stage in ('io','topology') or a.gpu_order!='0123' or a.image_transfer!='fp32'):
        p.error('hardware options require --mode vla')
    if a.diagnose and a.stage=='tune':
        p.error('synchronized diagnostics cannot be used to rank search candidates')
    if a.repeats<1 or a.envs<=0 or a.envs%4 or (not ppo and a.limit<=0) or a.steps<=0:
        p.error('use positive counts, envs multiple of 4')
    divisor=32 if a.grid=='sac-expanded' else a.envs
    if a.steps%divisor or (not ppo and a.stage!='rollout' and (a.warmup%divisor or not 64<=a.warmup<a.steps)):
        p.error('use aligned steps and warmup, warmup at least 64')
    if a.seed in range(101,101+a.repeats):
        p.error('overlap between tuning and validation seeds')
    layouts,design=describe(a)
    if a.stage in ('io','topology'):
        arms=[('fp32',a.gpu_order),('uint8',a.gpu_order)] if a.stage=='io' else [
            (a.image_transfer,a.gpu_order),(a.image_transfer,a.compare_order)]
        design={f'{a.layout}-{dtype}-{order}':(a.layout,2,a.envs,a.limit,True,dtype,order)
                for dtype,order in arms}
    grid=matched_space(layouts,a.max_groups) if matched else space(layouts,a.max_groups)
    start=(layouts[0],1,1) if matched else (layouts[0],1,16,16)
    if a.exclude:
        banned={tuple(x) for x in json.loads(a.exclude.read_text())}
        if a.stage!='tune' or banned-set(grid):
            p.error('exclusions must be valid points in this tuning grid')
        grid=[x for x in grid if x not in banned]
        if start not in grid:
            p.error('excluded reference; choose a common feasible start in code first')
    methods=['random','greedy','sa','ucb']
    tuning=a.stage=='tune'
    if tuning and not 1<=a.budget<=len(grid):
        p.error('budget exceeds search space')
    upper=(min(len(grid),1+len(methods)*(a.budget-1))+a.repeats*(len(methods)+1)
           if tuning else len(design)*a.repeats)
    print(f'{a.mode} {a.stage}: at most {upper} launches, {a.steps} transitions each',flush=True)
    if a.plan:
        print(f'{len(grid)} candidates' if tuning else design)
        return
    root=a.out
    protocol=json.loads(json.dumps(vars(a),default=str))
    if campaign is not None:
        # Only the coordinated static protocol can consume held-out matrix rows.
        if tuning:
            protocol['matrix_source']=campaign.matrix.name
        campaign.prepare(root,protocol)
    else:
        root.mkdir(parents=True,exist_ok=False)
        (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if a.exclude:
        (root/'excluded.json').write_text(json.dumps(sorted(banned)))
    table=root/'measurements.csv'

    def trial(spec,seed,tag):
        layout,k,envs,limit,pipe=spec[:5]
        dtype,order=spec[5:] or (a.image_transfer,a.gpu_order)
        run=root/tag
        if campaign is not None:
            previous=campaign.cached(root,tag,spec,seed)
            if previous is not None:
                return previous
        script='train_ppo.py' if ppo else 'train.py'
        cmd=[sys.executable,str(Path(__file__).with_name(script)),str(run),
             '--mode',a.mode,'--seed',str(seed),'--layout',layout,'--groups',str(k),
             '--envs',str(envs),'--steps',str(a.steps),'--batch','64']
        if ppo:
            cmd.extend(['--rollout-size',str(a.rollout_size),'--epochs',str(a.epochs)])
        else:
            cmd.extend(['--limit',str(limit),'--warmup',str(a.warmup),'--utd','1/4'])
            if a.algorithm=='sac':
                cmd.extend(['--algorithm','sac'])
        if pipe:
            cmd.append('--pipeline')
        if a.mode=='vla':
            cmd.extend(['--image-transfer',dtype,'--gpu-order',order])
            if a.diagnose:
                cmd.append('--diagnose')
        if a.checkpoint:
            cmd.extend(['--checkpoint',a.checkpoint])
        if a.stage=='rollout':
            cmd.append('--base-only')
        print(tag,spec,flush=True)
        with window(root,a.stage,tag,a.mode):
            start=perf_counter()
            with (root/(tag+'.log')).open('w') as f:
                if a.mode=='vla' and not a.no_host_monitor:
                    from host_probe import host_window
                    with subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT) as proc:
                        with host_window(proc.pid,run):
                            code=proc.wait()
                            elapsed=perf_counter()-start
                        if code:
                            raise subprocess.CalledProcessError(code,cmd)
                else:
                    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
                    elapsed=perf_counter()-start
        row=dict(tag=tag,seed=seed,process_s=elapsed,**summarize(run))
        with table.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row.keys())
            if f.tell()==0:
                writer.writeheader()
            writer.writerow(row)
        return row['rate']

    def full(x):
        if matched:
            return (x[0],x[1],a.envs,a.limit,x[2]==2)
        return (*x,x[1]>1)
    if tuning:
        # A shared cache counts as a query for every algorithm; no unseen score is exposed.
        reference=(layouts[0],1,1) if matched else (layouts[0],1,16,16)
        design={'fixed':full(reference)}
        cache={}
        def measure(x):
            if x not in cache:
                cache[x]=trial(full(x),a.seed,f'screen-{len(cache):03d}')
            return cache[x]
        for method in methods:
            history=select(method,grid,reference,a.budget,measure,a.seed)
            design[method]=full(max(history,key=history.get))
            (root/(method+'.json')).write_text(json.dumps(list(history.items()),indent=2))
    (root/'selected.json').write_text(json.dumps(design,indent=2))
    if campaign is not None and tuning:
        # Finish every search before the first held-out launch. The coordinator
        # returns real matrix rates; no duplicate runs or actors are created.
        campaign.lock_and_verify(design)
    rates={key:[] for key in design}
    for seed in range(101,101+a.repeats):
        order=list(design)
        if campaign is not None and not tuning:
            order.extend(campaign.extra_points(seed))
        random.Random(seed).shuffle(order)
        same={}
        for key in order:
            if isinstance(key,tuple):
                campaign.verify_extra(key,seed)
                continue
            spec=design[key]
            if spec not in same:
                same[spec]=(campaign.matrix_rate(spec,seed) if campaign is not None and tuning
                            else trial(spec,seed,f'{key}-{seed}'))
            rates[key].append(same[spec])
        (root/f'rates-{seed}.json').write_text(json.dumps({k:v[-1] for k,v in rates.items()}))
    comparison={'overall':paired(rates,next(iter(rates)))}
    if not tuning and a.stage not in ('io','topology'):
        for layout in layouts:
            subset={k:v for k,v in rates.items() if k.startswith(layout)}
            comparison[layout+'-overlap-control']=paired(subset,layout+'-split')
    (root/'comparison.json').write_text(json.dumps(comparison,indent=2))


if __name__=='__main__':
    main()
