"""A single, versioned UTF-8 return file for the PickCube scheduling study.

Run on the server: python results_txt.py
Read back offline: python results_txt.py rebuild results.txt --out recovered
No pickle, archive, model tensors, absolute paths or remote lookups.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from build_dashboard import add_traces, collect_pairs, hardware, preflight_checks, render_payload
from dashboard_data import collect, STAGES, ROUND_FIELDS, SAMPLE_KEYS, _json, _rows, _number
from schedule_plot import draw
from trace_adapter import EVENT_FIELDS, FLOW_FIELDS
from txt_traces import pack_trace, unpack_trace
from txt_eval import collect_evals, _wilson
from txt_figures import write_figures
import opt_contract as opt
import shared_records as shared

MAGIC='VLA-RESULTS/2'
LEGACY='VLA-RESULTS/1'
# Ordered column names are written once. Every trial is retained, including failures
# where the monitor recorded an exit but the training loop could not emit a summary.
COLUMNS={
    'RUN':('stage tag seed algorithm mode layout groups pipeline envs limit image_transfer gpu_order '
           'diagnose transitions updates seconds process_s host_overlap p95_collect_ms reset_extra_per_step '
           'queue_wait_s train_s high_triggers p95_version_gap completed successes '
           'rollout_size epochs rounds gae_s sync_s post_warmup_s sample_s '
           'cpu_mean_cores hot_thread_max_pct throttle_max_pct vol_s invol_s cpu_samples').split(),
    'GPU':'uuid used_mib total_mib util_pct power_w samples'.split(),
    'MEM':'device role group pid peak_allocated_bytes peak_reserved_bytes reserved_bytes'.split(),
    'SAMPLES':['t',*SAMPLE_KEYS],
    'PROGRESS':['t','pending','age'],
    'TIME':'stage cycle group start_s end_s'.split(),
    'ROUND':ROUND_FIELDS,
    'COST':'phase n p50 p95 bytes devices'.split(),
    'DEVICE':'device n p50 p95 items_s'.split(),
    'LINK':'direction src dst host_memory payload bytes median_us p95_us GB_s'.split()
}
PROTOCOL=('stage mode algorithm grid layout envs limit diagnose image_transfer gpu_order compare_order '
          'no_host_monitor steps warmup repeats budget max_groups seed rollout_size epochs matrix_source').split()
MANIFEST={
    'environment':'gpu_model gpu_count cpu_quota memory_gib versions project_commit_or_hash',
    'dataset':'source subset verified_sha256 actual_train actual_val train_transitions val_transitions split_csv_sha256',
    'hardware':'nvlink_observation peer_access_observation cpu_small cpu_full numa_placement chosen_order_pair '
               'order_rationale minimum_free_mib_per_card host_monitor_enabled profiler_scope runtime_role_migration',
    'sim':'task robot camera rgb_shape state_dim action_dim control control_hz reward horizon',
    'model':'architecture backbone revision sft_steps selected_step selection_reason checkpoint_sha256 val_mae',
    'rl':'selected_workloads selection_basis actual_trainable_parameters actual_reuse_rule actual_policy_lag_limit primary_algorithm',
    'evaluation':'selection_seed_range_inclusive test_seed_range_inclusive policies'
}
IDENT=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.+:-]{0,127}$')
PRIVATE=re.compile(r'(?:password|credential|secret|access.key|api.key|token|private.key|user(name)?|hostname|uuid|path)',re.I)
SENSITIVE=re.compile(r'(?:https?://|(?:^|[\s=])(\/|[A-Za-z]:[\\/])|GPU-[a-f0-9]{8}-|\bhf_[A-Za-z0-9]{8,}|\bsk-[A-Za-z0-9_-]{8,}|bearer\s+|(?:token|api.key|password|secret)\s*[:=])',re.I)
METHODS=('random','greedy','sa','ucb')


def dumps(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False,sort_keys=True)


def safe(x):
    """Keep only short notes and structured values, no arbitrary log dumps."""
    if isinstance(x,dict):
        return {str(k):safe(v) for k,v in x.items() if IDENT.fullmatch(str(k))
                and not PRIVATE.search(str(k)) and v not in (None,[],{},'')}
    if isinstance(x,list):
        return [safe(v) for v in x]
    if isinstance(x,str):
        if SENSITIVE.search(x) or '\n' in x or len(x)>300:
            return '[redacted]'
        return x.strip()
    return x


def pick(d,keys):
    return {k:d[k] for k in keys if k in d and d[k] not in (None,'',[],{})}


def metadata(root,notes):
    raw=_json(root/'manifest.json')
    if not raw:
        notes.append('manifest missing')
    result=pick(raw,'protocol status experiment_id planned_stages completed_stages excluded_runs failures missing_metrics deviations change_notes'.split())
    for group,keys in MANIFEST.items():
        result[group]=pick(raw.get(group) or {},keys.split())
    if not result.get('planned_stages'):
        notes.append('plan not registered')
    if not result.get('experiment_id'):
        notes.append('experiment id missing')
    if not safe(result['environment'].get('versions')) or not result['environment'].get('project_commit_or_hash'):
        notes.append('environment or training code revision missing')
    if raw.get('status') not in ('complete','completed'):
        notes.append('manifest status incomplete')
    if not re.fullmatch('[0-9a-fA-F]{64}',str(result['model'].get('checkpoint_sha256',''))):
        notes.append('checkpoint hash missing')
    if not re.fullmatch('[0-9a-fA-F]{64}',str(result['dataset'].get('verified_sha256',''))):
        notes.append('dataset verification missing')
    if result['dataset'].get('verified_sha256') and raw.get('dataset',{}).get('expected_sha256') not in (None,result['dataset']['verified_sha256']):
        notes.append('dataset hash mismatch')
    split=root.parent/'data'/'lerobot'/'split.csv'
    if split.is_file() and not split.is_symlink():
        rows=list(_rows(split))
        seeds={_number(r.get('episode_seed')) for r in rows}
        if (len(rows)!=997 or len(seeds)!=997 or None in seeds or
                Counter(r.get('split') for r in rows)!={'train':897,'val':100}):
            notes.append('dataset split counts or seeds invalid')
        actual={'split_csv_sha256':sha256(split.read_bytes()).hexdigest()}
        for kind in ('train','val'):
            steps=[_number(r.get('steps')) for r in rows if r.get('split')==kind]
            actual['actual_'+kind]=len(steps)
            if steps and all(v and v>0 for v in steps):
                actual[kind+'_transitions']=sum(steps)
            else:
                notes.append('invalid split transition counts')
        for key,v in actual.items():
            if result['dataset'].get(key) not in (None,v):
                notes.append('dataset manifest conflict '+key)
            result['dataset'][key]=v
    else:
        notes.append('split.csv unavailable')
    result=safe(result)
    if '[redacted]' in dumps(result):
        notes.append('metadata redacted')
    # Short fingerprint of each source file makes version differences discoverable.
    result['code']={p.name:sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(Path(__file__).parent.glob('*.py'))
                    if not p.name.startswith('test') and not p.is_symlink()}
    return result


def smaller(rows,limit):
    if len(rows)<=limit:
        return rows
    return [rows[round(i*(len(rows)-1)/(limit-1))] for i in range(limit)]


def packed(kind,row):
    return [row.get(k) for k in COLUMNS[kind]]


def unpack(kind,row):
    return dict(zip(COLUMNS[kind],row,strict=True))


def rounded(x):
    if isinstance(x,float):
        return float(f'{x:.8g}') if math.isfinite(x) else None
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return x


def stage_data(root,notes):
    plans={}
    for stage in STAGES:
        d=root/stage
        if d.is_symlink() or not d.is_dir():
            continue
        proto=_json(d/'protocol.json')
        record=pick(proto,PROTOCOL)
        expected={'matrix':'placement','cpu_small':'closed','cpu_full':'closed','diagnostic':'io'}
        label=stage.removeprefix('ppo_')
        if proto and proto.get('stage')!=expected.get(label,label):
            notes.append(stage+' mismatched protocol stage')
        if not proto:
            notes.append(stage+' missing protocol')
        for name in ('selected','excluded','profile_plan',*METHODS):
            p=d/(name+'.json')
            if p.exists() and not p.is_symlink():
                try:
                    record[name]=json.loads(p.read_text(encoding='utf-8'))
                except ValueError:
                    notes.append(stage+' invalid '+name)
        failures=[[_safeid(r.get('tag')),r.get('exit_code')] for r in _rows(d/'windows.csv')
                  if r.get('exit_code')!='0']
        if failures:
            record['failed']=failures
            notes.append(stage+' failed trials')
        if (d/'monitor_errors.csv').exists():
            notes.append(stage+' monitor errors')
        if not (d/'comparison.json').is_file():
            notes.append(stage+' unfinished')
        plans[stage]=safe(record)
    return plans


def _safeid(s):
    if not isinstance(s,str) or not IDENT.fullmatch(s):
        raise ValueError('unsafe or missing identifier')
    return s


def stats(rows,key,method=mean):
    xs=[r[key] for r in rows if r.get(key) is not None]
    return method(xs) if xs else None


def numeric_row(run,folder):
    s=dict(run['summary'])
    extra=_json(folder/'summary.json')
    clock_keys=('post_warmup_s','transitions_s','rate','seconds','process_s')
    for key in COLUMNS['RUN'][6:]:
        if key in ('gpu_order','image_transfer'):
            continue
        if key in ('pipeline','diagnose'):
            if str(s.get(key)).lower() not in ('false','true','0','1'):
                raise ValueError('invalid boolean in measurements.csv: '+key)
            s[key]=int(str(s.get(key)).lower() in ('true','1'))
        else:
            s[key]=_number(s.get(key,extra.get(key)))
    rows=run['series']
    s.update(stage=run['stage'],seed=_number(s.get('seed')),cpu_mean_cores=stats(rows,'cores'),
             hot_thread_max_pct=stats(rows,'hot_pct',max),throttle_max_pct=stats(rows,'throttle_pct',max),
             vol_s=stats(rows,'vol_s'),invol_s=stats(rows,'invol_s'),
             cpu_samples=sum(r.get('cores') is not None for r in rows))
    last=None
    for last in _rows(folder/'trace.csv'):
        pass
    if last:
        s['sample_s']=_number(last.get('sample_s'))
    for k,v in s.items():
        if k not in clock_keys:
            s[k]=rounded(v)
    return s


def verify_work(row,proto,folder):
    """Return reasons to exclude a trial from matched comparisons."""
    errors=[]
    n=row['transitions']
    if not n or n<0 or not row['seconds'] or row['seconds']<=0 or row['seed'] is None:
        raise ValueError('bad duration, seed or total count for '+row['tag'])
    if row['mode']!='vla':
        errors.append('non-VLA')
    alg=row['algorithm']
    cfg=_json(folder/'config.json')
    stage_proto=_json(folder.parent/'protocol.json')
    keys='mode seed algorithm layout groups pipeline envs diagnose gpu_order image_transfer'.split()
    if alg=='ppo':
        keys.extend(['rollout_size','epochs'])
    else:
        keys.append('limit')
    if (any(cfg.get(k)!=row.get(k) for k in keys) or cfg.get('steps')!=n
            or cfg.get('batch')!=64 or cfg.get('single') or not cfg.get('checkpoint')
            or cfg.get('checkpoint')!=stage_proto.get('checkpoint')
            or (alg=='sac' and (cfg.get('warmup')!=proto.get('warmup') or cfg.get('utd')!='1/4'))):
        errors.append('config')
    if alg!=proto.get('algorithm') or proto.get('steps')!=n:
        errors.append('protocol')
    if bool(row['diagnose'])!=bool(proto.get('diagnose')) or bool(row['diagnose'])!=(row['stage'] in ('diagnostic','ppo_diagnostic')):
        errors.append('diagnostic')
    label=row['stage'].removeprefix('ppo_')
    if proto.get('stage')!={'matrix':'placement','cpu_small':'closed','cpu_full':'closed','diagnostic':'io'}.get(label,label):
        errors.append('stage')
    stat=_json(folder/'summary.json')
    if not stat or stat.get('updates')!=row['updates'] or stat.get('transitions')!=n or stat.get('algorithm')!=alg:
        errors.append('summary')
    elif not math.isclose(stat.get('seconds',0),row['seconds'],rel_tol=1e-6):
        errors.append('timing')
    if alg=='ppo':
        length,epochs=row['rollout_size'],row['epochs']
        rr=list(_rows(folder/'rounds.csv'))
        if (not length or not epochs or length%64 or n%length or n*epochs//64!=row['updates']
                or length!=proto.get('rollout_size') or epochs!=proto.get('epochs')
                or len(rr)!=n//length or any(
                    [_number(r.get(k)) for k in ('behavior_version','published_version','transitions','updates',
                      'total_transitions','total_updates')]!=[i,i+1,length,length*epochs//64,(i+1)*length,(i+1)*length*epochs//64]
                    for i,r in enumerate(rr))):
            errors.append('PPO rounds')
    elif alg=='sac':
        warmup=proto.get('warmup')
        if warmup is None or row['updates']!=int((n-warmup)*Fraction(1,4)):
            errors.append('SAC updates')
        tail=None
        for tail in _rows(folder/'trace.csv'):
            pass
        if not tail or _number(tail.get('pending'))!=0 or _number(tail.get('inserted'))!=n:
            errors.append('SAC debt')
    elif alg!='base' or row['updates']!=0:
        errors.append('control')
    return errors


def encode_trial(root,run,rid,uid,detail,notes):
    stage=run['stage']
    folder=root/stage/_safeid(run['summary']['tag'])
    result={}
    if run['gpus']:
        result['GPU']=[packed('GPU',dict(g,uuid=uid(g['uuid']))) for g in run['gpus']]
    if detail:
        # PID is replaced with an ordinal, still allowing simultaneous process peaks to be distinguished.
        pid={}
        for m in run['memory']:
            process=pid.setdefault(m['pid'],len(pid)+1)
            result.setdefault('MEM',[]).append(packed('MEM',dict(m,pid=process)))
        for label,key,limit in [('SAMPLES','series',16),('PROGRESS','progress',16),
                                ('ROUND','rounds',32)]:
            if run[key]:
                result[label]=[packed(label,x) for x in smaller(run[key],limit)]
        rows=run['timeline']
        if rows:
            # Only contiguous rows: do not fabricate a Gantt chart from scattered samples.
            at=max(0,(len(rows)-16)//2)
            result['TIME']=[packed('TIME',r) for r in rows[at:at+16]]
    if run['costs']:
        for c in run['costs']:
            result.setdefault('COST',[]).append(packed('COST',dict(c,devices=[packed('DEVICE',d) for d in c['devices']])))
    result={k:v if k=='TIME' else rounded(v) for k,v in result.items()}
    if stage in ('diagnostic','ppo_diagnostic'):
        if run['costs']:
            try:
                result['TRACE']=pack_trace(folder)
            except (OSError,ValueError,KeyError,TypeError,csv.Error) as exc:
                notes.append(stage+'/'+folder.name+' trace '+type(exc).__name__)
        else:
            notes.append(stage+'/'+folder.name+' missing costs')
    return result


def matches_arm(row,proto,arm):
    spec=proto.get('selected',{}).get(arm)
    if not isinstance(spec,list) or len(spec) not in (5,7):
        return False
    expected=spec[:5]+(spec[5:] or [proto.get('image_transfer'),proto.get('gpu_order')])
    keys=('layout','groups','envs','limit','pipeline','image_transfer','gpu_order')
    return expected==[row[k] for k in keys]


def checked_pairs(root,records,plans,bad,notes):
    """Map tuner aliases to the real run ID; never count a screen result as evaluation."""
    source=collect_pairs(root)
    index={(row['stage'],row['tag']):i for i,row in enumerate(records) if i not in bad}
    mapping={}
    for stage,arms in source.items():
        if stage.endswith('cpu_pair'):
            continue
        spec=plans[stage].get('selected',{})
        matrix=shared.matrix_for(stage,plans)
        if stage.endswith('tune') and any(records[i]['stage']==stage
                and records[i]['tag'].startswith('screen-') for i in bad):
            notes.append(stage+' excluded screening trial invalidates selection')
            continue
        for arm,values in arms.items():
            _safeid(arm)
            for seed,v in values.items():
                if not 101<=int(seed)<101+int(plans[stage].get('repeats',0)):
                    notes.append(stage+' unexpected validation seed')
                    continue
                candidates=[arm]+[k for k,x in spec.items() if arm in spec and x==spec[arm] and k!=arm]
                rid=next((index[stage,k+'-'+seed] for k in candidates if (stage,k+'-'+seed) in index),None)
                if matrix:
                    matches=[i for (st,_),i in index.items() if st==matrix and records[i]['seed']==int(seed)
                             and matches_arm(records[i],plans[stage],arm)]
                    rid=matches[0] if len(matches)==1 else None
                row=records[rid] if rid is not None else None
                if (not row or not matches_arm(row,plans[stage],arm) or row['diagnose']
                        or row['seed']!=int(seed) or row['transitions']!=8192
                        or not math.isclose(row['transitions']/row['seconds'],v,rel_tol=1e-6)):
                    notes.append(stage+' unmatched pair '+arm+'-'+seed)
                    continue
                mapping.setdefault(stage,{}).setdefault(arm,[]).append(rid)
    for stage,proto in plans.items():
        if not proto.get('diagnose') and proto.get('mode')=='vla':
            if not mapping.get(stage):
                notes.append(stage+' no verified formal pairs')
            elif any(len(mapping[stage].get(k,[]))!=proto.get('repeats') for k in proto.get('selected',{})):
                notes.append(stage+' incomplete seed coverage')
    # Capture which two CPU comparisons were checked against the same original checkpoint.
    for prefix in ('','ppo_'):
        combined=prefix+'cpu_pair'
        if combined in source:
            for suffix in ('cpu_small','cpu_full'):
                for arm,ids in mapping.get(prefix+suffix,{}).items():
                    mapping.setdefault(combined,{})[prefix+suffix+'-'+arm]=ids
    return mapping


def gather(root):
    root=Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError('use the local runs directory')
    notes=[]
    meta=metadata(root,notes)
    plans=stage_data(root,notes)
    studies=opt.discover(root)
    all_stages=set(plans)|{s['stage'] for s in studies}
    planned=meta.get('planned_stages',[])
    for name in planned:
        if name not in all_stages and name not in ('hardware','preflight','val','test'):
            notes.append('missing stage '+str(name))
    for name in sorted(all_stages):
        if name not in planned:
            notes.append('unregistered stage '+name)
        if name not in meta.get('completed_stages',[]):
            notes.append('stage not marked complete '+name)
    checkpoints={_json(root/stage/'protocol.json').get('checkpoint') for stage in all_stages}
    if len(checkpoints)>1:
        notes.append('different checkpoint identifiers across stages')
    hw=hardware(root)
    cards=hw.get('cards',[])
    aliases={card['uuid']:'g'+str(card['logical']) for card in cards if card.get('uuid')}
    def uid(key):
        return aliases.setdefault(key,'unmapped'+str(len(aliases)))
    for d in cards:
        d['uuid']=uid(d.get('uuid'))
        d.pop('pci_bus_id',None)
        d.pop('nvidia_smi_index',None)
    links=hw.pop('transfers',[])
    if len(links)!=196 or len(cards)!=4 or any(l.get('median_us') is None for l in links):
        notes.append('topology or transfer coverage incomplete')
    checks=preflight_checks(root)
    if not checks and ('preflight' in planned or any(x.endswith('tune') for x in plans)):
        notes.append('missing memory preflight')
    for c in checks:
        for g in c.get('cards',[]):
            g['uuid']=uid(g.get('uuid'))
        if c.get('status')!='sampled_within_limit':
            notes.append('preflight review '+c['tag'])
    data=collect(root,full_series=True)
    add_traces(root,data)
    runs=sorted(data['runs'],key=lambda r:(r['stage'],int(r['summary']['seed']),r['summary']['tag']))
    records,details,bad,observed=[],{},[],set()
    missing=Counter()
    excluded=set()
    for item in meta.get('excluded_runs',[]):
        if isinstance(item,dict):
            item=str(item.get('stage'))+'/'+str(item.get('tag'))
        if isinstance(item,str) and item.count('/')==1:
            excluded.add(tuple(item.split('/')))
        else:
            notes.append('invalid excluded_runs entry')
    for i,run in enumerate(runs):
        stage=run['stage']
        tag=_safeid(run['summary']['tag'])
        folder=root/stage/tag
        row=numeric_row(run,folder)
        reasons=verify_work(row,plans[stage],folder)
        if (stage,tag) in excluded:
            reasons.append('excluded by manifest')
        if reasons:
            bad.append(i)
            notes.append(stage+'/'+tag+' '+','.join(reasons))
        if len(run['gpus'])!=4 or any(g.get('used_mib') is None or g['samples']<2 for g in run['gpus']):
            missing[stage+' GPU']+=1
        if not run['memory']:
            missing[stage+' memory']+=1
        if row['cpu_samples']<2 or _json(folder/'host_info.json').get('error'):
            missing[stage+' CPU']+=1
        if not run['timeline']:
            missing[stage+' timeline']+=1
        if (stage,tag) in observed:
            raise ValueError('duplicate run: '+stage+'/'+tag)
        observed.add((stage,tag))
        records.append(row)
        # Pin the representative to the protocol's first validation seed, not the fastest.
        detail=bool(row['diagnose']) or row['seed']==101 and not tag.startswith('screen-')
        details[i]=encode_trial(root,run,i,uid,detail,notes)
    required_new=set()
    for i in bad:
        excluded.add((records[i]['stage'],records[i]['tag']))
    for study in studies:
        stage=study['stage']
        if not study['complete']:
            notes.append(stage+' incomplete optimization study')
        if study['kind']=='search':
            for method in opt.METHODS:
                if method not in study['selected']:
                    notes.append(stage+' no feasible winner '+method)
        failed=violated=0
        def rejected(r):
            return ((stage,r['tag']) in excluded or tuple(shared.source(study,r).split('/')) in excluded)
        tainted=any(r['mode']=='screen' and rejected(r) for r in study['trials'])
        for row in study['trials']:
            key=(stage,row['tag'])
            observed.add(key)
            if rejected(row):
                notes.append(stage+'/'+row['tag']+' manual exclusion')
                if row['mode']=='screen':
                    notes.append(stage+' excluded screen affects selection, repeat study')
            if row['mode']=='verify' and (rejected(row) or tainted):
                row.update(ok=False,feasible=False,reason='excluded_screen' if tainted else 'excluded')
                row.pop('decisions',None)
            if not row['ok']:
                failed+=1
            elif not row['feasible']:
                violated+=row['mode']=='verify'
            elif row['mode']=='verify':
                required_new.add(tuple(shared.source(study,row).split('/')))
        if failed or violated:
            notes.append(f'{stage} invalid trials {failed}, confirmation violations {violated}')
    if excluded-observed:
        notes.append('excluded_runs contains unmeasured trials')
    if not runs and not studies:
        notes.append('no completed trial')
    eligible={(r['stage'],r['tag']) for i,r in enumerate(records) if i not in bad and not r['diagnose']
              and not r['tag'].startswith('screen-') and r['algorithm'] in ('sac','ppo')}
    eligible.update(required_new)
    for name in plans:
        if not any(r['stage']==name for r in records):
            notes.append(name+' no completed trial')
    for k,v in sorted(missing.items()):
        notes.append(f'{k} incomplete in {v} trial(s)')
    pairs=checked_pairs(root,records,plans,bad,notes)
    evaluations=collect_evals(root,notes)
    for ev in evaluations:
        if ev['split']!='test':
            continue
        cfg=_json(root/'test'/ev['tag']/'config.json')
        origin=ev['source']
        if origin!='base' and origin:
            stage,tag=origin.split('/')
            expected=_json(root/stage/'protocol.json').get('checkpoint')
            if (stage,tag) not in eligible or not expected or cfg.get('checkpoint')!=expected:
                ev['valid']=False
                notes.append('test/'+ev['tag']+' unverified actor or checkpoint')
        elif not cfg.get('checkpoint') or checkpoints and cfg.get('checkpoint') not in checkpoints:
            ev['valid']=False
            notes.append('test/'+ev['tag']+' unverified base checkpoint')
    required={records[i]['stage']+'/'+records[i]['tag'] for stage in ('tune','ppo_tune')
              for ids in pairs.get(stage,{}).values() for i in ids}
    required.update(stage+'/'+tag for stage,tag in required_new)
    tested={ev['source'] for ev in evaluations if ev['split']=='test' and ev['valid']}
    for missing_source in sorted(required-tested):
        notes.append('no verified test for '+missing_source)
    if any(v.startswith('unmapped') for v in aliases.values()):
        notes.append('unmapped GPU identifiers')
    for split in ('val','test'):
        if not any(r['split']==split and r['valid'] for r in evaluations):
            notes.append('no valid '+split+' evaluation')
    if not runs and not studies and not evaluations and not cards and not plans and not checks and not meta.get('failures'):
        raise ValueError('No server measurements or failure records found. Check --runs.')
    if meta.get('failures') or meta.get('missing_metrics'):
        notes.append('see recorded failures or gaps')
    result=dict(meta=meta,plans=plans,studies=studies,records=records,details=details,hardware=rounded(hw),
                links=rounded(links),preflight=checks,pairs=pairs,evaluations=evaluations,
                notes=sorted(set(notes)),invalid=bad)
    return result


def serialize(data):
    r=data['records']
    status='REVIEW' if data['notes'] else 'OK'
    overview=dict(status=status,runs=len(r),evaluations=len(data['evaluations']),
                  diagnostic_windows=sum('TRACE' in x for x in data['details'].values()),
                  warnings=len(data['notes']))
    studies=data.get('studies',[])
    overview.update(studies=len(studies),optimization_trials=sum(len(s['trials']) for s in studies),
                    rolling_windows=sum(len(r.get('decisions',[])) for s in studies for r in s['trials']))
    lines=[MAGIC]
    def add(kind,value):
        lines.append(kind+'\t'+dumps(value))
    add('INFO',overview)
    add('META',data['meta'])
    add('WARN',data['notes'])
    add('EXCLUDE',data['invalid'])
    for name,proto in data['plans'].items():
        add('PLAN',[name,proto])
    add('FIELDS',COLUMNS)
    add('OPT_FIELDS',opt.SCHEMA)
    for study in studies:
        block=opt.pack(study)
        if study.get('sources'):
            block[0]['sources']=study['sources']
        add('STUDY',block)
    for i,row in enumerate(r):
        add('RUN',[i,*packed('RUN',row)])
    add('PAIR',data['pairs'])
    for row in data['evaluations']:
        add('EVAL',row)
    add('HARDWARE',data['hardware'])
    for transfer in data['links']:
        add('LINK',packed('LINK',transfer))
    for pre in data['preflight']:
        add('PREFLIGHT',pre)
    for i,parts in data['details'].items():
        for key,rows in parts.items():
            add(key,[i,rows])
    body='\n'.join(lines)+'\n'
    if SENSITIVE.search(body) or re.search(r'["\s](?:/Users/|/home/|/root/|/mnt/|/var/|/private/|/tmp/|[A-Za-z]:\\\\)',body):
        raise ValueError('Sensitive URL, path, GPU UUID or secret detected. Sanitize manifest and trial labels first.')
    return body+'SHA256\t'+sha256(body.encode()).hexdigest()+'\n'


def reject_float(x):
    raise ValueError('non-finite value '+x)


def load(path):
    text=Path(path).read_text(encoding='utf-8-sig')
    lines=text.splitlines()
    if not lines or lines[0] not in (MAGIC,LEGACY):
        raise ValueError('Expected VLA-RESULTS/2 or /1')
    body='\n'.join(lines[:-1])+'\n'
    if lines[-1]!='SHA256\t'+sha256(body.encode()).hexdigest():
        raise ValueError('Checksum mismatch or truncated TXT. Use the original attachment.')
    data=dict(plans={},records=[],details={},links=[],evaluations=[],preflight=[],studies=[])
    unique={'INFO':'info','META':'meta','WARN':'notes','EXCLUDE':'invalid','FIELDS':'columns',
            'PAIR':'pairs','HARDWARE':'hardware'}
    if lines[0]==MAGIC:
        unique['OPT_FIELDS']='opt_columns'
    for line in lines[1:-1]:
        key,raw=line.split('\t',1)
        v=json.loads(raw,parse_constant=reject_float)
        if key in unique:
            if unique[key] in data:
                raise ValueError('Duplicate section '+key)
            data[unique[key]]=v
        elif key=='STUDY' and lines[0]==MAGIC:
            data['studies'].append(opt.unpack(v))
        elif key=='PLAN':
            name,proto=v
            if name not in STAGES or name in data['plans']:
                raise ValueError('Invalid stage')
            data['plans'][name]=proto
        elif key=='RUN':
            if v[0]!=len(data['records']):
                raise ValueError('Non-contiguous run IDs')
            s=unpack('RUN',v[1:])
            if s['stage'] not in data['plans'] or not _safeid(s['tag']) or not s['seconds'] or s['seconds']<=0:
                raise ValueError('Bad run identity or duration')
            data['records'].append(s)
            data['details'][v[0]]={}
        elif key=='LINK':
            data['links'].append(unpack('LINK',v))
        elif key in ('EVAL','PREFLIGHT'):
            data['evaluations' if key=='EVAL' else 'preflight'].append(v)
        elif key in ('GPU','MEM','SAMPLES','PROGRESS','ROUND','TIME','COST','TRACE'):
            rid,rows=v
            if rid not in data['details'] or key in data['details'][rid]:
                raise ValueError('Invalid trace/measurement reference')
            if key=='TRACE':
                unpack_trace(rows)
            else:
                for row in rows:
                    item=unpack(key,row)
                    if key=='COST':
                        for d in item['devices']:
                            unpack('DEVICE',d)
            data['details'][rid][key]=rows
        else:
            raise ValueError('Unknown TXT section '+key)
    if any(k not in data for k in unique.values()) or data['columns']!=COLUMNS:
        raise ValueError('Missing section or unsupported column schema')
    info=data['info']
    studies=data['studies']
    if lines[0]==MAGIC and (data['opt_columns']!=opt.SCHEMA or info['studies']!=len(studies)
            or len({s['stage'] for s in studies})!=len(studies)
            or info['optimization_trials']!=sum(len(s['trials']) for s in studies)
            or info['rolling_windows']!=sum(len(r.get('decisions',[])) for s in studies for r in s['trials'])):
        raise ValueError('Invalid optimization schema or counts')
    if (info['runs']!=len(data['records']) or info['evaluations']!=len(data['evaluations'])
            or info['warnings']!=len(data['notes']) or info['status']!=('REVIEW' if data['notes'] else 'OK')
            or info['diagnostic_windows']!=sum('TRACE' in d for d in data['details'].values())):
        raise ValueError('Record counts disagree')
    if any(i not in data['details'] for i in data['invalid']):
        raise ValueError('Invalid excluded trial ID')
    for e in data['evaluations']:
        _safeid(e['tag'])
        if e['split'] not in ('val','test') or type(e['valid']) is not bool:
            raise ValueError('Invalid evaluation')
        if not e['valid']:
            continue
        n=e['n']
        if (n!=(20 if e['split']=='val' else 100) or len(e['success_bits'])!=n
                or not re.fullmatch('[01]+',e['success_bits']) or e['wins']!=e['success_bits'].count('1')
                or not math.isclose(e['rate'],e['wins']/n)
                or not all(math.isclose(x,y) for x,y in zip(_wilson(e['wins'],n),(e['lo'],e['hi'])))):
            raise ValueError('Invalid independent evaluation counts or Wilson interval')
    shared.check_sources(studies,data['records'],data['plans'],data['invalid'])
    for stage,arms in data['pairs'].items():
        for arm,ids in arms.items():
            _safeid(arm)
            seen=set()
            for rid in ids:
                if rid not in data['details'] or rid in data['invalid']:
                    raise ValueError('Unknown or excluded trial in comparison')
                r=data['records'][rid]
                expected,name=stage,arm
                if stage in ('cpu_pair','ppo_cpu_pair'):
                    expected,_,name=arm.partition('-')
                    if expected not in (stage[:-4]+'small',stage[:-4]+'full'):
                        raise ValueError('Invalid CPU comparison arm')
                matrix=shared.matrix_for(expected,data['plans'])
                proto=data['plans'][expected]
                expected=matrix or expected
                alg='base' if expected=='rollout' else 'ppo' if expected.startswith('ppo_') else 'sac'
                if (r['stage']!=expected or r['diagnose'] or r['mode']!='vla' or r['transitions']!=8192
                        or r['algorithm']!=alg or r['updates']!={'base':0,'sac':1792,'ppo':512}[alg]
                        or not matches_arm(r,proto,name) or not 101<=r['seed']<101+proto['repeats']
                        or r['tag'].startswith('screen-') or r['seed'] in seen):
                    raise ValueError('Mixed workload, seed or stage in comparison')
                seen.add(r['seed'])
    return data


def pair_rates(data):
    """Recompute from measured work and seconds, even for shared tuning trials."""
    records=data['records']
    return {stage:{name:{str(records[i]['seed']):records[i]['transitions']/records[i]['seconds']
                         for i in ids} for name,ids in arms.items()} for stage,arms in data['pairs'].items()}


def contrasts(stage,arms,proto):
    """Predefined contrasts. A partial return must not silently change the control."""
    kind=stage.removeprefix('ppo_')
    if kind=='cpu_pair':
        for key in sorted(arms):
            if 'cpu_full-' in key:
                yield key.replace('cpu_full-','cpu_small-'),key
    elif kind=='tune':
        for key in METHODS:
            yield 'fixed',key
    elif kind in ('io','topology'):
        dtype='fp32' if kind=='io' else proto['image_transfer']
        base=f"{proto['layout']}-{dtype}-{proto['gpu_order']}"
        for key in sorted(arms):
            if key!=base:
                yield base,key
    else:
        for layout in sorted({name.split('-')[0] for name in arms}):
            yield layout+'-whole',layout+'-split'
            yield layout+'-split',layout+'-pipe'
            yield layout+'-whole',layout+'-pipe'
            if kind=='matrix' and layout!='121':
                for timing in ('whole','split','pipe'):
                    yield '121-'+timing,layout+'-'+timing


COMPARISON_FIELDS=('stage reference candidate n seeds ref_rate mean_rate mean_gain_pct '
                   'sd_gain_pct mean_time_saved_pct paired_gain_pct').split()
EVALUATION_FIELDS=('split tag source valid n wins rate lo hi steps_mean reward_mean '
                   'seed_hash initial_hash success_bits').split()


def comparisons(data):
    result=[]
    for stage,arms in pair_rates(data).items():
        for ref,cand in contrasts(stage,arms,data['plans'].get(stage,{})):
            a,b=arms.get(ref,{}),arms.get(cand,{})
            seeds=sorted(a.keys() & b.keys(),key=int)
            if not seeds:
                continue
            gains=[100*(b[s]/a[s]-1) for s in seeds]
            result.append(dict(stage=stage,reference=ref,candidate=cand,n=len(seeds),
                               seeds=' '.join(seeds),ref_rate=mean(a[s] for s in seeds),
                               mean_rate=mean(b[s] for s in seeds),mean_gain_pct=mean(gains),
                               sd_gain_pct=stdev(gains) if len(seeds)>1 else None,
                               mean_time_saved_pct=mean(100*(1-a[s]/b[s]) for s in seeds),
                               paired_gain_pct=dumps(gains)))
    return result


def table(path,fields,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        for row in rows:
            # Keep text cells inert when CSV files are opened as spreadsheets.
            writer.writerow({k:"'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@'))
                             else v for k,v in row.items()})


def material(data,paired,windows,figures):
    """Produce an evidence appendix, leaving research claims to the report author."""
    info=data['info']
    lines=['# 四卡 VLA 调度实验数据附录','',
           f"核查状态 **{info['status']}**。共收到 {info['runs']} 次运行、{info['evaluations']} 份评估和 {info['diagnostic_windows']} 个诊断窗口。",
           '正式比较按阶段和相同训练种子配对。筛选、同步诊断及工作量不符的运行均不进入比较。','']
    if data['notes']:
        lines+=['## 待核查项','',*[f'- {str(n).replace("<","&lt;")}' for n in data['notes']],'']
    lines+=['## 调度与吞吐','',
            '吞吐为总转移数除以应用计时秒数，包含预热及末尾排空。逐种子计算候选吞吐相对基线的增幅后取均值。标准差单位为百分点。单个配对无法估计样本标准差。','']
    for stage in sorted(data['pairs']):
        subset=[c for c in paired if c['stage']==stage]
        if not subset:
            continue
        lines+=[f'### {stage}','','| 基线 | 候选 | 配对数 | 基线条/s | 候选条/s | 吞吐增幅 | 标准差 | 等量省时 |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for c in subset:
            sd='—' if c['sd_gain_pct'] is None else f"{c['sd_gain_pct']:.2f}"
            lines.append(f"| {c['reference']} | {c['candidate']} | {c['n']} | {c['ref_rate']:.2f} | "
                         f"{c['mean_rate']:.2f} | {c['mean_gain_pct']:+.2f}% | {sd} | {c['mean_time_saved_pct']:+.2f}% |")
        lines.append('')
    if not paired:
        lines+=['缺少可配对的正式结果。','']
    if 'throughput.svg' in figures:
        lines+=['![同种子配对吞吐增幅](throughput.svg)','']
    lines+=['## 独立评估','','训练期间成功次数仅作运行检查。验证集用于选模，测试集按训练种子分别报告。不同策略使用同一组场景，不能将回合数相加扩大样本量。','',
            '| 集合 | 评估标签 | 权重来源 | 成功数 | 成功率 | Wilson 95% 区间 |',
            '|---|---|---|---:|---:|---:|']
    for e in data['evaluations']:
        if e['valid']:
            lines.append(f"| {e['split']} | {e['tag']} | {e['source']} | {e['wins']}/{e['n']} | "
                         f"{e['rate']:.1%} | {e['lo']:.1%} – {e['hi']:.1%} |")
    if not any(e['valid'] for e in data['evaluations']):
        lines+=['| — | 缺少通过核查的评估 | — | — | — | — |']
    if 'success.svg' in figures:
        lines+=['','![独立测试成功率](success.svg)']
    lines+=['','## 设备与数据流','',
            '[离线看板](dashboard.html) 结合逐卡采样、进程分配器峰值和诊断阶段耗时。代表性窗口展示关联设备的主机计时区间，包含传输和等待。区间重叠无法证明 GPU 内核并发。','']
    for title,path in windows:
        lines+=[f'![{title}]({path}/schedule.svg)',f'{title} · [事件表]({path}/events.csv) · [数据流]({path}/flows.csv)','']
    if not windows:
        lines+=['缺少可用的分设备诊断事件，无法还原训练设备时间线。','']
    return '\n'.join(lines)+'\n'


DETAIL_MAP=dict(GPU='gpus',MEM='memory',SAMPLES='series',PROGRESS='progress',
                TIME='timeline',ROUND='rounds',COST='costs')


def rebuild(data,destination):
    dest=Path(destination)
    dest.mkdir(parents=True,exist_ok=False)
    paired=comparisons(data)
    trials,windows,view=[],[],[]
    detail_tables=defaultdict(list)
    for i,r in enumerate(data['records']):
        s=dict(r)
        stage=s.pop('stage')
        s.update(rate=s['transitions']/s['seconds'],updates_s=s['updates']/s['seconds'] if s['updates'] is not None else None,
                 diagnose=bool(s['diagnose']),pipeline=bool(s['pipeline']),
                 policy_regime={'ppo':'on_policy','sac':'off_policy','base':'inference_only'}.get(s['algorithm']))
        trials.append(dict(id=i,stage=stage,**s,excluded=i in data['invalid'],
                           reserved_gpu_s=4*s['process_s'] if s['process_s'] is not None and s['mode']=='vla' else None))
        run=dict(stage=stage,summary=s)
        parts=data['details'][i]
        for name,key in DETAIL_MAP.items():
            run[key]=[unpack(name,row) for row in parts.get(name,[])]
            for row in run[key]:
                if name=='COST':
                    row['devices']=[unpack('DEVICE',d) for d in row['devices']]
                detail_tables[name].append(dict(run_id=i,**{k:dumps(v) if isinstance(v,list) else v
                                                          for k,v in row.items()}))
        if 'TRACE' in parts:
            block=parts['TRACE']
            events,flows=unpack_trace(block)
            folder=dest/f'trace-{i:04d}'
            folder.mkdir()
            caption=f"{stage} / {s['tag']} · 周期 {block['cycle']}"
            svg=draw(events,flows,title=caption,note='同步诊断 · 主机计时，区间包含等待。箭头标记有据可查的数据交接。',
                     start=block['lo'],end=block['hi'],compact=True,flow_mode='data')
            table(folder/'events.csv',EVENT_FIELDS,events)
            table(folder/'flows.csv',FLOW_FIELDS,flows)
            (folder/'schedule.svg').write_text(svg,encoding='utf-8')
            run['schedule_svg']=b64encode(svg.encode('utf-8')).decode('ascii')
            windows.append((caption,folder.name))
        view.append(run)
    table(dest/'trials.csv',['id',*COLUMNS['RUN'],'policy_regime','rate','updates_s','excluded','reserved_gpu_s'],trials)
    table(dest/'comparisons.csv',COMPARISON_FIELDS,paired)
    table(dest/'evaluation.csv',EVALUATION_FIELDS,data['evaluations'])
    table(dest/'links.csv',COLUMNS['LINK'],data['links'])
    for name,rows in detail_tables.items():
        table(dest/(name.lower()+'.csv'),['run_id',*COLUMNS[name]],rows)
    for key,name in [('meta','manifest'),('plans','protocols'),('notes','warnings'),('pairs','pairs'),
                     ('hardware','hardware'),('preflight','preflight')]:
        (dest/(name+'.json')).write_text(json.dumps(data[key],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    payload=dict(runs=view,pairs=pair_rates(data),preflight=data['preflight'],
                 hardware=dict(data['hardware'],transfers=data['links']))
    notice=('<main><div class="panel">TXT 摘要 · '+data['info']['status']+
            '　诊断及正式种子 101 提供代表性细节。其他运行保留汇总。曲线最多 16 点，进程号和设备标识已匿名化。'
            '查看报告附录中的缺失项，教学演算参数另列。</div>')
    dashboard=render_payload(payload).replace('<main>',notice,1).replace('最多 80 个连续事件','最多 16 个连续事件').replace(
        '最多展示 200 个时间点','最多展示 16 个时间点')
    (dest/'dashboard.html').write_text(dashboard,encoding='utf-8')
    figures=write_figures(dest,paired,data['evaluations'])
    opt.write_outputs(dest,data['studies'])
    shared.annotate(dest,data)
    report=material(data,paired,windows,figures)
    if data['studies']:
        report=report.replace('共收到','前两层及原版对照共收到',1)
        report='# 智能优化主实验\n\n[第三、四层定量结果](optimization-results.md) · [交互图](optimization.html)\n\n'+report
    (dest/'report-results.md').write_text(report,encoding='utf-8')
    return dest


def export(root,path,force=False):
    path=Path(path)
    if path.is_symlink() or path.exists() and not force:
        raise FileExistsError('Output exists. Choose another --out or use --force for a previous TXT.')
    if path.suffix.lower()!='.txt':
        raise ValueError('Use a .txt destination')
    if path.exists():
        load(path)  # never replace unrelated text with --force
    contents=serialize(gather(root))
    with NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as tmp:
        scratch=Path(tmp.name)
        tmp.write(contents)
    try:
        restored=load(scratch)
        if force:
            scratch.replace(path)
        else:
            os.link(scratch,path)  # atomic no-clobber publish in same directory
        return restored
    finally:
        scratch.unlink(missing_ok=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='export',choices=('export','check','rebuild'))
    p.add_argument('source',nargs='?',type=Path)
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path)
    p.add_argument('--force',action='store_true',help='replace a previously verified TXT export')
    args=p.parse_args()
    try:
        if args.action=='export':
            if args.source:
                p.error('name the input directory with --runs')
            path=args.out or Path('results.txt')
            data=export(args.runs,path,args.force)
        else:
            path=args.source or Path('results.txt')
            data=load(path)
            if args.action=='rebuild':
                print(rebuild(data,args.out or Path('recovered')))
        print(f"{path}  {path.stat().st_size:,} bytes  {dumps(data['info'])}")
        for warning in data['notes']:
            print('  -',warning)
    except (OSError,ValueError,TypeError,KeyError,IndexError,csv.Error,OverflowError) as exc:
        p.error(str(exc))


if __name__=='__main__':
    main()
