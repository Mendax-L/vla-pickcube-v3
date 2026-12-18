"""Physical sources for shared trials. Pure stdlib, also used on TXT import."""
import csv
from pathlib import Path
from opt_contract import require, close


def prefix(algorithm):
    return 'ppo_' if algorithm=='ppo' else ''


def point(spec):
    layout,k,e,h,pipeline=spec
    if e!=16 or (k,bool(pipeline)) not in ((1,False),(2,False),(2,True)):
        raise ValueError('Not a matched point')
    return layout,k,int(pipeline),'fp32','0123',h or 0


def source(s,row):
    return s.get('sources',{}).get(row['tag'],s['stage']+'/'+row['tag'])


def matrix_for(stage, plans):
    """Allow exactly one alias direction, with the original held-out protocol."""
    p=plans[stage]
    other=p.get('matrix_source')
    if other is None:
        return None
    permitted={'tune':'matrix','ppo_tune':'ppo_matrix'}
    require(stage in permitted and other==permitted[stage] and p.get('stage')=='tune'
            and p.get('grid')=='matched' and p.get('max_groups')==2
            and p.get('seed')==42 and p.get('repeats')==3,'invalid matrix source')
    if other not in plans:  # interrupted before any held-out launches
        return other
    m=plans[other]
    keys='mode algorithm steps envs image_transfer gpu_order limit warmup rollout_size epochs diagnose no_host_monitor'.split()
    require(m['stage']=='placement' and m.get('repeats')==4
            and all(p.get(k)==m.get(k) for k in keys),'matrix protocol differs')
    return other


def check_sources(studies, records, plans, bad):
    """A single measurement has one physical identity, even across optimizers."""
    index={r['stage']+'/'+r['tag']:(i,r) for i,r in enumerate(records)}
    for stage in plans:
        matrix_for(stage,plans)
    for s in studies:
        refs=s.get('sources',{})
        rows={r['tag']:r for r in s['trials']}
        require(isinstance(refs,dict) and set(refs)<=rows.keys()
                and len(set(refs.values()))==len(refs),'inconsistent shared measurements')
        for tag,name in refs.items():
            r=rows[tag]
            require(s['kind']=='search' and s['config']['search_seed']==42 and name in index,
                    'unknown measurement source')
            i,b=index[name]
            pre=prefix(s['algorithm'])
            expected=pre+('tune' if r['mode']=='screen' else 'matrix')
            require(b['stage']==expected and b['algorithm']==s['algorithm'] and b['envs']==16
                    and b['mode']=='vla' and not b['diagnose'] and b['seed']==r['seed']
                    and b['transitions']==8192 and b['tag'].startswith('screen-')==(r['mode']=='screen')
                    and matrix_for(pre+'tune',plans)==pre+'matrix','source protocol')
            expected_x=[b['layout'],b['groups'],int(b['pipeline']),b['image_transfer'],b['gpu_order'],b['limit'] or 0]
            require(expected_x==r['x'] and close(r['process_s'],b['process_s']),'source identity')
            if i in bad and r['mode']=='screen':
                require(all(not v['ok'] for v in rows.values() if v['mode']=='verify'),
                        'excluded source must invalidate downstream comparisons')
                continue
            require(not r['ok'] or i not in bad and close(r['seconds'],b['seconds'])
                    and r['updates']==b['updates'],'source accounting')


def summary(data):
    """Count physical launches separately from the number of protocol references."""
    records=data['records']
    unique={r['stage']+'/'+r['tag']:r.get('process_s') for r in records}
    out=[]
    for stage,p in data['plans'].items():
        if not p.get('matrix_source'):
            continue
        for arm,ids in data['pairs'].get(stage,{}).items():
            for i in ids:
                r=records[i]
                out.append((stage,arm,r['seed'],r['stage']+'/'+r['tag']))
    for s in data['studies']:
        for r in s['trials']:
            name=source(s,r)
            if r['tag'] in s.get('sources',{}):
                out.append((s['stage'],r['tag'],r['seed'],name))
            else:
                unique[name]=r['process_s']
    return unique,out


def annotate(dest,data):
    dest=Path(dest)
    unique,out=summary(data)
    if not out:
        return
    with (dest/'reuse.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['stage','reference','seed','physical_source'])
        w.writerows(out)
    times=[t for t in unique.values() if t is not None]
    note=('## 物理运行与跨层复用\n\n'
          f'RUN 与 STUDY 合计记录 {len(unique)} 次不同的物理启动。'
          f'其中 {len(times)} 次有进程耗时，合计 {4*sum(times):.1f} 预留卡秒。'
          '范围包括有记录的诊断及采集，不含 SFT、预检与任务测试。'
          '共享运行的逻辑引用见 [reuse.csv](reuse.csv)。同一来源只贡献一次测量。'
          '下文各阶段卡秒包含引用的运行，不能再相加。\n\n')
    path=dest/'optimization-results.md'
    if path.exists():
        body=path.read_text(encoding='utf-8').replace('唯一运行共预留','阶段内去重后折算')
        path.write_text(body.replace('## ',note+'## ',1),encoding='utf-8')
