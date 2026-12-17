"""Server entry point. Real trials only. One ledger per workload and optimizer seed."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

from dashboard_data import _json
from host_probe import host_window, _cgroups
from telemetry import window
from opt_metrics import calibrate, unit_costs, measured
from opt_contract import discover, validate, stage_name, write_outputs
from rolling import POLICIES, normalize

HERE=Path(__file__).resolve().parent


def save(path,data):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf-8')
    temp.replace(path)


def quota():
    capacity=float(len(os.sched_getaffinity(0)))
    for d in _cgroups(os.getpid()):
        p=d/'cpu.max'
        if p.is_file():
            n,period=p.read_text().split()
            if n!='max':
                capacity=min(capacity,int(n)/int(period))
    return capacity


def command(alg,folder,ckpt,x,seed,settings=None):
    layout,k,pipe,fmt,order,h=x
    script='train_ppo.py' if alg=='ppo' else 'train.py'
    cmd=[sys.executable,str(HERE/script),str(folder),'--mode','vla','--checkpoint',ckpt,
         '--envs','16','--batch','64','--steps','8192','--groups',str(k),'--layout',layout,
         '--gpu-order',order,'--image-transfer',fmt,'--seed',str(seed)]
    if pipe:
        cmd+=['--pipeline']
    if alg=='ppo':
        cmd+=['--epochs','4','--rollout-size','512']
    else:
        cmd+=['--algorithm','sac','--warmup','1024','--utd','1/4','--limit',str(h)]
    if settings:
        cmd+=['--rolling-config',str(settings)]
    return cmd


def actual_devices(root):
    import torch
    from probe_links import cuda_identifier, query
    cards=sorted(_json(root/'hardware/topology.json')['devices'],key=lambda c:c['logical'])
    assigned=[s.strip() for s in os.environ.get('VLA_GPU_UUIDS','').split(',')]
    if (torch.cuda.device_count()!=4 or [c['logical'] for c in cards]!=list(range(4))
            or len(set(assigned))!=4 or assigned!=[c['uuid'] for c in cards]):
        raise ValueError('Recheck logical GPU order, VLA_GPU_UUIDS and topology.json')
    for i in range(4):
        u=query(cuda_identifier(i),('uuid',)).get('uuid')
        if u!=assigned[i]:
            raise ValueError('CUDA logical order differs from calibration')
    return assigned


class Study:
    def __init__(self,a,kind,seed,devices,calibration):
        self.args,self.devices,self.table=a,devices,calibration
        stage=stage_name(kind,a.algorithm,seed)
        self.d=a.runs/stage
        self.ckpt=a.checkpoint
        limit=0 if a.algorithm=='ppo' else 16
        self.start=('211',1,0,'fp32','0123',limit)
        self.fixed=('121',2,1,'uint8','0123',limit)
        down,up=unit_costs(calibration,self.start)
        cap=quota()
        cfg=dict(algorithm=a.algorithm,repeats=a.repeats,search_seed=seed,orders=['0123',a.compare_order],
                 reserve_mib=a.reserve_mib,cpu_cores=a.cpu_cores or .90*cap,capacity=cap,
                 link_budget_s=a.link_budget_s or 1.3*(8192*down+8208*up),
                 steps=8192,batch=64,envs=16,budget=a.budget if kind=='search' else 0,
                 scenarios=list(a.scenarios) if kind=='rolling' else [],
                 delay_ms=a.delay_ms,horizon=a.horizon,switch_prior_s=a.switch_prior_s)
        if kind=='search':
            from advanced_search import space, METHODS
            self.grid=space(a.algorithm,cfg['orders'])
            cfg.update(methods=list(METHODS),space_size=len(self.grid),population=4)
        else:
            cfg.update(methods=list(POLICIES))
        self.cfg=cfg
        self.path=self.d/'study.json'
        self.data=dict(stage=stage,kind=kind,algorithm=a.algorithm,config=cfg,trials=[],
                       queries={},selected={},pareto={},verify={},complete=False)
        # These private guards never enter results.txt. Reusing results after a
        # checkpoint, training code or device change would invalidate the cache.
        hashes={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
                ('backend.py','train.py','train_ppo.py','sac.py','ppo.py','rolling.py','opt_metrics.py',
                 'advanced_search.py','opt_study.py','opt_contract.py')}
        private=dict(checkpoint=self.ckpt,devices=devices,code=hashes,manifest_checkpoint=
                     _json(a.runs/'manifest.json').get('model',{}).get('checkpoint_sha256'),
                     links=sha256((a.runs/'hardware/transfers.csv').read_bytes()).hexdigest())
        if a.resume and self.path.is_file():
            self.data=_json(self.path)
            if self.data.get('config')!=cfg or _json(self.d/'protocol.json')!=private:
                raise ValueError('Resume protocol changed. Use a separate runs root.')
        else:
            self.d.mkdir(parents=True,exist_ok=False)
            save(self.d/'protocol.json',private)
            save(self.path,self.data)
        self.previous={r['tag']:r for r in self.data['trials']}

    def trial(self,tag,x,seed,mode,scenario=None,policy=None):
        base=dict(tag=tag,x=list(x),seed=seed,mode=mode)
        if policy:
            base.update(policy=policy,scenario=scenario)
        if tag in self.previous:
            row=self.previous[tag]
            if any(row.get(k)!=v for k,v in base.items()):
                raise ValueError('Cached point mismatch '+tag)
            return row
        folder,logs=self.d/tag,self.d/'telemetry'/tag
        if folder.exists() or logs.exists():
            raise FileExistsError(f'Interrupted {tag}. Preserve both trial and telemetry folders outside this study before --resume.')
        logs.mkdir(parents=True)
        settings=None
        if policy:
            settings=logs/'rolling.json'
            save(settings,normalize(dict(policy=policy,scenario=scenario,reserve_mib=self.cfg['reserve_mib'],
                           horizon=self.cfg['horizon'],switch_prior_s=self.cfg['switch_prior_s'],
                           delay_ms=self.cfg['delay_ms'])))
        cmd=command(self.args.algorithm,folder,self.ckpt,x,seed,settings)
        row=dict(**base,ok=False,feasible=False)
        print(self.d.name,tag,x,flush=True)
        begin=perf_counter()
        try:
            with window(logs,self.d.name,tag,'vla'):
                with (logs/'train.log').open('x') as log:
                    start=perf_counter()
                    with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT) as proc:
                        with host_window(proc.pid,folder):
                            code=proc.wait()
                            row['process_s']=perf_counter()-start
                        if code:
                            raise subprocess.CalledProcessError(code,cmd)
            if _json(folder/'config.json').get('checkpoint')!=self.ckpt:
                raise ValueError('wrong base checkpoint')
            if settings and _json(folder/'config.json').get('rolling_config')!=_json(settings):
                raise ValueError('wrong rolling configuration')
            measured(folder,logs,self.devices,self.table,self.cfg,row)
            json.dumps(row,allow_nan=False)
        except subprocess.CalledProcessError as exc:
            row['reason']='exit_'+str(exc.returncode)
        except (KeyError,ValueError,OSError,TypeError,RuntimeError,IndexError,csv.Error) as exc:
            (logs/'measurement_error.txt').write_text(str(exc),encoding='utf-8')
            row.update(ok=False,feasible=False,reason='invalid_'+type(exc).__name__)
        row.setdefault('process_s',perf_counter()-begin)
        if not row['ok']:
            # Avoid exporting malformed raw decisions. They remain in the server logs.
            row={k:v for k,v in row.items() if k in (*base,'ok','feasible','reason','process_s')}
        self.data['trials'].append(row)
        self.previous[tag]=row
        save(self.path,self.data)
        print('  ',row['reason'] or 'feasible',row.get('rate'),flush=True)
        return row

    def search(self):
        from advanced_search import select, winner, pareto
        d=self.data
        seed=self.cfg['search_seed']
        # Shared observations are keyed by the physical configuration, never by
        # method. Each call is charged even if a previous method paid for the run.
        features={x:unit_costs(self.table,x) for x in self.grid}
        methods=self.cfg['methods'].copy()
        random.Random(seed).shuffle(methods)
        chosen={'fixed':self.start}
        for method in methods:
            tags=[]
            def measure(x):
                row=self.trial(f'screen-{self.grid.index(x):03d}',x,seed,'screen')
                tags.append(row['tag'])
                return row
            hist=select(method,self.grid,self.start,self.cfg['budget'],measure,seed=seed,
                        features=features,population=4)
            d['queries'][method]=tags
            d['pareto'][method]=[hist[x]['tag'] for x in pareto(hist)]
            win=winner(hist)
            if win is not None:
                chosen[method]=win
                d['selected'][method]=hist[win]['tag']
            save(self.path,d)
        d['selected']['fixed']=f'screen-{self.grid.index(self.start):03d}'
        for seed in range(101,101+self.cfg['repeats']):
            order=list(dict.fromkeys(chosen.values()))
            random.Random(seed).shuffle(order)
            for x in order:
                row=self.trial(f'point-{self.grid.index(x):03d}-{seed}',x,seed,'verify')
                for name,target in chosen.items():
                    if x==target:
                        group=d['verify'].setdefault(name,[])
                        if row['tag'] not in group:
                            group.append(row['tag'])
                save(self.path,d)

    def rolling(self):
        for seed in range(101,101+self.cfg['repeats']):
            arms=[(scenario,policy) for scenario in self.cfg['scenarios'] for policy in POLICIES]
            random.Random(seed).shuffle(arms)
            for scenario,policy in arms:
                tag=f'{scenario}-{policy}-{seed}'
                self.trial(tag,self.fixed,seed,'verify',scenario,policy)
                tags=self.data['verify'].setdefault(scenario+'/'+policy,[])
                if tag not in tags:
                    tags.append(tag)
                save(self.path,self.data)

    def run(self):
        if not self.data['complete']:
            (self.search if self.data['kind']=='search' else self.rolling)()
            self.data['complete']=True
            validate(self.data)
            save(self.path,self.data)
        return self.data


def evaluate(root,studies,ckpt):
    targets={'base':None}
    for d in studies:
        if not d['complete'] or _json(root/d['stage']/'protocol.json')['checkpoint']!=ckpt:
            raise ValueError('Lock study and checkpoint before independent test')
        tags={tag for ids in d['verify'].values() for tag in ids}
        for row in d['trials']:
            if row['tag'] in tags and row['ok'] and row['feasible']:
                label=d['stage']+'-'+row['tag']
                targets[label]=root/d['stage']/row['tag']/'actor.pt'
    for label,actor in targets.items():
        folder=root/'test'/label
        if folder.exists():
            cfg=_json(folder/'config.json')
            if (cfg.get('checkpoint')!=ckpt or cfg.get('actor')!=(str(actor) if actor else None)
                    or not _json(folder/'summary.json')):
                raise ValueError('Check existing evaluation '+label)
            continue
        cmd=[sys.executable,str(HERE/'evaluate_pickcube.py'),str(folder),'--checkpoint',ckpt]
        cmd+=['--eval-actor',str(actor)] if actor else ['--base-only']
        subprocess.run(cmd,check=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['search','rolling','evaluate','view'])
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--algorithm',choices=['ppo','sac'])
    p.add_argument('--checkpoint')
    p.add_argument('--search-seeds',nargs='+',type=int,default=[42])
    p.add_argument('--budget',type=int,default=12)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--compare-order',default='0132')
    p.add_argument('--reserve-mib',type=float,default=4096)
    p.add_argument('--cpu-cores',type=float)
    p.add_argument('--link-budget-s',type=float)
    p.add_argument('--scenarios',nargs='+',choices=['natural','shift'],default=['natural','shift'])
    p.add_argument('--delay-ms',type=float,default=2.)
    p.add_argument('--horizon',type=int,default=3)
    p.add_argument('--switch-prior-s',type=float,default=.01)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan',action='store_true')
    a=p.parse_args()
    if a.action=='view':
        write_outputs(a.runs,discover(a.runs))
        return
    if not a.algorithm or not (a.checkpoint or a.plan):
        p.error('Select --algorithm and --checkpoint explicitly')
    if a.action=='evaluate':
        studies=[d for d in discover(a.runs) if d['algorithm']==a.algorithm]
        if not studies:
            p.error('No selected study')
        if a.plan:
            print('Unique eligible actor tests plus frozen base, 100 episodes each')
        else:
            evaluate(a.runs,studies,a.checkpoint)
        return
    if (a.repeats<1 or not 1<=a.horizon<=32 or a.switch_prior_s<0 or not math.isfinite(a.switch_prior_s)
        or not 0<a.delay_ms<=10000 or len(set(a.scenarios))!=len(a.scenarios)
        or sorted(a.compare_order)!=list('0123') or a.compare_order=='0123'
        or any(v is not None and (not math.isfinite(v) or v<=0) for v in (a.cpu_cores,a.link_budget_s,a.reserve_mib))):
        p.error('Check repeats, unique scenarios, horizon, budgets, permutation and thresholds')
    if a.action=='search':
        from advanced_search import space, METHODS
        n=len(space(a.algorithm,('0123',a.compare_order)))
        seeds=a.search_seeds
        if (not 4<=a.budget<=n or len(set(seeds))!=len(seeds)
                or any(not 0<=s<=999999 or s in range(101,101+a.repeats) for s in seeds)):
            p.error('Use budget 4..grid size, distinct search seeds outside validation')
        bound=len(seeds)*(min(n,1+len(METHODS)*(a.budget-1))+(len(METHODS)+1)*a.repeats)
        print('Space',n,'upper bound on launches',bound,'each 8192 transitions')
    else:
        seeds=[42]
        print('Rolling launches',len(a.scenarios)*len(POLICIES)*a.repeats,'each 16 windows')
    if a.plan:
        return
    devices=actual_devices(a.runs)
    calibration=calibrate(a.runs)
    for seed in seeds:
        Study(a,a.action,seed,devices,calibration).run()
    write_outputs(a.runs,discover(a.runs))


if __name__=='__main__':
    main()
