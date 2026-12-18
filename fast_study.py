"""Shared physical measurements for a fresh, pre-registered static campaign.

One physical launch can answer several *matched* questions. All proposals are
locked before any evaluation on seeds 101..104. No early stopping or downsampling.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from dashboard_data import _json, _rows
from opt_contract import require, write_outputs
from opt_metrics import calibrate, measured
from opt_study import Study, actual_devices, save, HERE
from parallel_eval import exclusive, run_targets
from shared_records import point, prefix, source, check_sources


def ledger(folder):
    index={}
    for row in _rows(folder/'measurements.csv'):
        cfg=_json(folder/row['tag']/'config.json')
        x=(cfg['layout'],cfg['groups'],int(cfg['pipeline']),cfg['image_transfer'],
           cfg['gpu_order'],cfg.get('limit') or 0)
        key=(x,cfg['seed'])
        require(key not in index and int(row['seed'])==key[1],'ambiguous static ledger')
        index[key]=row
    return index


def in_matrix(x,alg):
    return x[3:]==('fp32','0123',0 if alg=='ppo' else 16)


def measurement_logs(folder,tag,dest):
    """Narrow the shared per-stage telemetry to the requested process window."""
    require(not (folder/'monitor_errors.csv').exists(),'check shared GPU monitor')
    windows=[r for r in _rows(folder/'windows.csv') if r['tag']==tag]
    require(len(windows)==1 and windows[0]['exit_code']=='0','missing or repeated GPU window')
    with (dest/'windows.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=windows[0].keys())
        w.writeheader()
        w.writerows(windows)
    # resource_metrics filters gpu.csv by this window's UTC endpoints.
    copyfile(folder/'gpu.csv',dest/'gpu.csv')


def fingerprint(a,devices):
    """Private resume keys. Never place paths or UUIDs in the portable TXT."""
    root=a.runs
    manifest=_json(root/'manifest.json')
    model=manifest.get('model',{}).get('checkpoint_sha256')
    require(re.fullmatch('[0-9a-fA-F]{64}',str(model)) and manifest.get('experiment_id'),
            'register experiment_id and the frozen checkpoint digest in manifest.json')
    ckpt=Path(a.checkpoint)
    require(ckpt.is_dir() and (ckpt/'config.json').is_file(),'local frozen checkpoint required')
    inputs=[p for p in sorted(ckpt.rglob('*')) if p.is_file()]
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    digest=sha256()
    for path in inputs:
        digest.update(str(path.relative_to(ckpt)).encode()+b'\0')
        digest.update(str(path.stat().st_size).encode()+b'\0')
        with path.open('rb') as f:
            for part in iter(lambda:f.read(2**20),b''):
                digest.update(part)
    return dict(experiment=manifest['experiment_id'],algorithm=a.algorithm,checkpoint=str(ckpt.resolve()),
                checkpoint_sha256=model,tree=digest.hexdigest(),devices=devices,
                environment=manifest.get('environment'),affinity=sorted(os.sched_getaffinity(0)),
                exclude=sha(a.exclude) if a.exclude else None,
                code={p.name:sha(p) for p in sorted(HERE.glob('*.py')) if not p.name.startswith('test')},
                calibration=sha(root/'hardware/transfers.csv'))


class Campaign(Study):
    def __init__(self,a,devices,table):
        self.tune=a.runs/(prefix(a.algorithm)+'tune')
        self.matrix=a.runs/(prefix(a.algorithm)+'matrix')
        self.guard=a.runs/('static-'+a.algorithm+'.json')
        self.matrix_started=False
        self.held={}
        token=fingerprint(a,devices)
        if self.guard.exists():
            require(a.resume and _json(self.guard)==token,'different static protocol or missing --resume')
        else:
            folders=[self.tune,self.matrix,a.runs/('opt_'+a.algorithm)]
            require(not any(p.exists() for p in folders),'do not splice a new campaign into existing stages')
            save(self.guard,token)
        super().__init__(a,'search',42,devices,table)
        self.data.setdefault('sources',{})
        self.common=['--mode','vla','--checkpoint',a.checkpoint,'--algorithm',a.algorithm,
                     '--steps','8192','--envs','16']
        self.common+=['--warmup','1024'] if a.algorithm=='sac' else ['--rollout-size','512','--epochs','4']

    def prepare(self,root,protocol):
        if root.exists():
            require(self.args.resume and _json(root/'protocol.json')==protocol,'incompatible static stage')
        else:
            root.mkdir()
            save(root/'protocol.json',protocol)
        self.held[root]={r['tag']:r for r in ledger(root).values()}

    def cached(self,root,tag,spec,seed):
        # Resume only complete, protocol-matched rows. Never re-run failed tags
        # under the same name or infer a measurement from an unfinished log.
        row=self.held[root].get(tag)
        if not row:
            require(not (root/tag).exists() and not (root/(tag+'.log')).exists()
                    and not any(w['tag']==tag for w in _rows(root/'windows.csv')),
                    'interrupted static launch: audit '+tag+' before retry')
            return None
        f=root/tag
        cfg=_json(f/'config.json')
        x=(cfg['layout'],cfg['groups'],int(cfg['pipeline']),cfg['image_transfer'],
           cfg['gpu_order'],cfg.get('limit') or 0)
        require(x==point(spec) and cfg['seed']==seed and cfg['algorithm']==self.args.algorithm
                and cfg['checkpoint']==self.ckpt and cfg['steps']==8192 and cfg['batch']==64
                and cfg['envs']==16 and not cfg.get('rolling_config') and not cfg['diagnose']
                and (f/'actor.pt').is_file(),'changed shared configuration')
        from study import summarize
        rate=summarize(f)['rate']
        require(math.isclose(rate,float(row['rate'])),'changed shared throughput')
        return rate

    def launch(self):
        from study import main
        args=['tune',str(self.tune),*self.common,'--grid','matched','--budget','4','--repeats','3']
        if self.args.exclude:
            args.extend(['--exclude',str(self.args.exclude)])
        main(args,campaign=self)

    def lock_and_verify(self,design):
        # Invoked only once the four L2 searches have made all their selections.
        self.screen_cache=ledger(self.tune)
        require(all(seed==42 for _,seed in self.screen_cache),'unexpected L2 screening seed')
        self.run()  # L3 selection, then its first verification request opens the matrix
        if not self.matrix_started:  # fully complete resume
            self.confirm_cache=ledger(self.matrix)

    def prepare_confirmations(self):
        from study import main
        require(set(self.data['queries'])==set(self.cfg['methods'])
                and 'fixed' in self.data['selected'],'cannot launch held-out jobs before selection')
        locked=dict(matched=_json(self.tune/'selected.json'),advanced=self.data['selected'],
                    queries=self.data['queries'])
        path=self.d/'locked.json'
        if path.exists():
            require(_json(path)==locked,'selection changed since validation began')
        else:
            require(not self.matrix.exists(),'unexpected pre-existing validation data')
            save(path,locked)
        self.matrix_started=True
        main(['placement',str(self.matrix),*self.common,'--repeats','4'],campaign=self)
        self.confirm_cache=ledger(self.matrix)

    def extra_points(self,seed):
        # Shuffle all physical verification jobs within each seed block. Historical
        # seed 104 belongs only to the nine-cell placement comparison.
        if seed>103:
            return []
        xs={tuple(self.previous[t]['x']) for t in self.data['selected'].values()}
        return sorted(x for x in xs if not in_matrix(x,self.args.algorithm))

    def verify_extra(self,x,seed):
        super().trial(f'point-{self.grid.index(x):03d}-{seed}',x,seed,'verify')

    def matrix_rate(self,spec,seed):
        return float(self.confirm_cache[point(spec),seed]['rate'])

    def trial(self,tag,x,seed,mode,scenario=None,policy=None):
        if mode=='verify' and not self.matrix_started:
            self.prepare_confirmations()
        if tag in self.previous:
            return super().trial(tag,x,seed,mode)
        if mode=='screen':
            folder=self.tune
            raw=self.screen_cache.get((x,seed))
            if raw is None:
                return super().trial(tag,x,seed,mode)
        else:
            folder=self.matrix
            raw=self.confirm_cache[x,seed]
        # The optimizer sees this observation only after asking for this point.
        observed=folder/raw['tag']
        cfg=_json(observed/'config.json')
        require(cfg['checkpoint']==self.ckpt and not cfg.get('rolling_config'),'wrong physical source')
        row=dict(tag=tag,x=list(x),seed=seed,mode=mode,process_s=float(raw['process_s']))
        try:
            with TemporaryDirectory() as temp:
                measurement_logs(folder,raw['tag'],Path(temp))
                measured(observed,Path(temp),self.devices,self.table,self.cfg,row)
        except (KeyError,ValueError,OSError,TypeError,RuntimeError,IndexError,csv.Error) as exc:
            # A telemetry gap still costs one query. No selective retry.
            (self.d/(tag+'-measurement-error.txt')).write_text(str(exc),encoding='utf-8')
            row=dict(tag=tag,x=list(x),seed=seed,mode=mode,process_s=float(raw['process_s']),
                     ok=False,feasible=False,reason='invalid_'+type(exc).__name__)
        self.data['sources'][tag]=folder.name+'/'+raw['tag']
        self.previous[tag]=row
        self.data['trials'].append(row)
        save(self.path,self.data)
        print('Reused',self.data['sources'][tag],tag,row['reason'] or 'feasible',flush=True)
        return row


def targets_for(root,data,alg,ckpt):
    """Return each eligible physical actor once, including matched L2 selections."""
    check_sources(data['studies'],data['records'],data['plans'],data['invalid'])
    targets={'base':None}
    def add(name):
        stage,tag=name.split('/')
        require(re.fullmatch('[A-Za-z0-9_-]+',tag)
                and _json(root/stage/'protocol.json').get('checkpoint')==ckpt,
                'wrong validation source or checkpoint')
        targets[stage+'-'+tag]=root/stage/tag/'actor.pt'
    tune=prefix(alg)+'tune'
    if tune in data['plans']:
        require((root/tune/'comparison.json').is_file(),'finish matched selection before evaluation')
        for ids in data['pairs'].get(tune,{}).values():
            for i in ids:
                r=data['records'][i]
                add(r['stage']+'/'+r['tag'])
    for d in data['studies']:
        if d['algorithm']!=alg:
            continue
        require(d['complete'] and _json(root/d['stage']/'protocol.json').get('checkpoint')==ckpt,
                'lock this branch and check the checkpoint first')
        tags={t for ids in d['verify'].values() for t in ids}
        for r in d['trials']:
            if r['tag'] in tags and r['ok'] and r['feasible']:
                add(source(d,r))
    return targets


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['static','rolling','evaluate','view'])
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--algorithm',choices=['ppo','sac'])
    p.add_argument('--checkpoint')
    p.add_argument('--exclude',type=Path,help='predeclared L2 matched exclusions')
    p.add_argument('--workers',type=int,choices=range(1,5),default=1)
    p.add_argument('--compare-order',default='0132')
    p.add_argument('--reserve-mib',type=float,default=4096)
    p.add_argument('--cpu-cores',type=float)
    p.add_argument('--link-budget-s',type=float)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.repeats,a.budget,a.scenarios=3,12,['natural','shift']
    a.delay_ms,a.horizon,a.switch_prior_s=2.,3,.01
    if a.action!='view' and (not a.algorithm or not (a.checkpoint or a.plan)):
        p.error('specify --algorithm and a locked --checkpoint')
    if (sorted(a.compare_order)!=list('0123') or a.compare_order=='0123' or
            any(v is not None and (not math.isfinite(v) or v<=0)
                for v in (a.cpu_cores,a.link_budget_s,a.reserve_mib))):
        p.error('invalid order or hardware limits')
    if a.workers!=1 and a.action!='evaluate':
        p.error('parallelism is only for independent tests')
    if a.exclude and a.action!='static':
        p.error('--exclude applies only to matched L2 screening')
    if a.plan:
        if a.action=='static':
            screens=36 if a.algorithm=='ppo' else 75
            print(f'Unique static launches <= {screens+36+18}: shared screening <= {screens}, '
                  'matrix 36, extra validation <= 18. Each uses 8192 transitions.')
        elif a.action=='rolling':
            print('30 separate launches, 8192 transitions each, both scenarios')
        elif a.action=='evaluate':
            print('100 episodes per unique policy, including frozen base. Workers:',a.workers)
        return
    from results_txt import gather
    from shared_records import annotate
    if a.action=='evaluate':
        data=gather(a.runs)
        targets=targets_for(a.runs,data,a.algorithm,a.checkpoint)
        print('Unique test targets including base:',len(targets),flush=True)
        run_targets(a.runs,a.checkpoint,targets,workers=a.workers)
        return
    with exclusive(a.runs):
        if a.action!='view':
            devices=actual_devices(a.runs)
            table=calibrate(a.runs)
            if a.action=='static':
                Campaign(a,devices,table).launch()
            else:
                Study(a,'rolling',42,devices,table).run()
        data=gather(a.runs)
        check_sources(data['studies'],data['records'],data['plans'],data['invalid'])
        write_outputs(a.runs,data['studies'])
        annotate(a.runs,data)


if __name__=='__main__':
    main()
