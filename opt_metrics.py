"""Measured objectives and constraints for four-GPU trials. No torch dependency."""
from collections import defaultdict
import math
from statistics import mean
from dashboard_data import _rows, _json, _time, _number, _host


def calibrate(root):
    """Pageable host transport only. Returns microseconds for an E=16 payload."""
    table={}
    for r in _rows(root/'hardware'/'transfers.csv'):
        if r.get('host_memory')!='pageable' or r.get('status')!='ok':
            continue
        direction=r['direction']
        if direction not in ('H2D','D2H'):
            continue
        for fmt in ('fp32','uint8'):
            if r['payload']=='rgb_'+fmt+'_E16':
                key=(direction,r['dst' if direction=='H2D' else 'src'],fmt)
                t=_number(r['median_us'])
                if t and t>0:
                    table[key]=t
    for g in '0123':
        for d,f in (('D2H','uint8'),('H2D','fp32'),('H2D','uint8')):
            if (d,g,f) not in table:
                raise ValueError(f'Missing {d} card {g} RGB {f} calibration')
    return table


def unit_costs(table,x):
    # Aggregate single-route service seconds per image. This is not concurrent wall time.
    layout,_,_,dtype,order,_=x
    s,i,_=map(int,layout)
    down=mean(table['D2H',g,'uint8'] for g in order[:s])/16e6
    up=mean(table['H2D',g,dtype] for g in order[s:s+i])/16e6
    return down,up


def image_costs(folder,table,x,decisions):
    """Include initial H2D but exclude startup D2H. Reset encodes are full groups."""
    link=0.
    images=regular=0
    rates={k:unit_costs(table,(k,*x[1:4],order,x[5]))
           for k,order in [('121','0123'),('112','0132')]} if decisions else {}
    fixed=unit_costs(table,x)
    for row in _rows(folder/'timeline.csv'):
        name=row['stage']
        if name not in ('init','infer','reset_infer'):
            continue
        n=int(row['batch'])
        idx=max(0,int(row['cycle']))//32
        down,up=rates[decisions[idx]['layout']] if decisions else fixed
        images+=n
        regular+=n if name=='infer' else 0
        link+=n*(up+(0 if name=='init' else down))
    if regular!=8192 or images<8208:
        raise ValueError('incomplete image trace')
    return images*128*128*3*(4 if x[3]=='fp32' else 1)/2**20,link


def energy(samples,start,end):
    """Trapezoidal integral of synchronized power samples, clipped to app window."""
    points=sorted((t,p) for t,p in samples if p is not None and p>0)
    if end<=start or len(points)<2 or sum(start<=t<=end for t,p in points)<2:
        raise ValueError('power coverage')
    if points[0][0]>start+2.5 or points[-1][0]<end-2.5:
        raise ValueError('power endpoints')
    # Endpoints without a bracketing observation use the nearest power within 2.5 s.
    points=[(min(start,points[0][0]),points[0][1]),*points,
            (max(end,points[-1][0]),points[-1][1])]
    total=0.
    for (t0,p0),(t1,p1) in zip(points,points[1:]):
        a,b=max(start,t0),min(end,t1)
        if b<=a:
            continue
        if t1-t0>2.5:
            raise ValueError('power gap')
        total+=(b-a)*(p0+(p1-p0)*((a+b)/2-t0)/(t1-t0))
    return total


def resource_metrics(folder,logs,devices,stat):
    start,end=(_time(stat.get(k)) for k in ('app_start_utc','app_end_utc'))
    if start is None or end is None or abs((end-start)-stat['seconds'])>max(.05,stat['seconds']*.001):
        raise ValueError('clock mismatch')
    windows=list(_rows(logs/'windows.csv'))
    if len(windows)!=1 or windows[0]['exit_code']!='0' or (logs/'monitor_errors.csv').exists():
        raise ValueError('GPU telemetry')
    lo,hi=(_time(windows[0][k]) for k in ('start_utc','end_utc'))
    gpu=defaultdict(list)
    for r in _rows(logs/'gpu.csv'):
        t=_time(r['timestamp_utc'])
        if t is not None and lo<=t<=hi:
            gpu[r['gpu_uuid']].append((t,_number(r['power_w']),_number(r['memory_total_mib']),
                                       _number(r['memory_used_mib']),_number(r['utilization_pct'])))
    if set(gpu)!=set(devices) or len(devices)!=4:
        raise ValueError('GPU mapping')
    cards=[]
    for u in devices:
        rows=sorted(gpu[u])
        ticks=[lo,*[r[0] for r in rows],hi]
        if max(b-a for a,b in zip(ticks,ticks[1:]))>2.5:
            raise ValueError('memory gap')
        if any(not total or used is None or not 0<=used<=total for _,_,total,used,_ in rows):
            raise ValueError('memory counters')
        util=[u for t,_,_,_,u in rows if start<=t<=end and u is not None]
        cards.append(dict(free_mib=min(total-used for _,_,total,used,_ in rows),
                          used_mib=max(r[3] for r in rows),util_pct=mean(util) if util else None,
                          energy_j=energy([(t,p) for t,p,*_ in rows],start,end)))
    host=_host(folder,start,end)
    cpu=sorted((t,d['cores']) for t,d in host.items() if d.get('cores') is not None)
    ticks=[start,*[t for t,_ in cpu],end]
    if (len(cpu)<2 or min(v for _,v in cpu)<0 or max(b-a for a,b in zip(ticks,ticks[1:]))>2.5
            or _json(folder/'host_info.json').get('error')):
        raise ValueError('CPU coverage')
    return dict(cards=cards,energy_j=sum(c['energy_j'] for c in cards),
                free_mib=min(c['free_mib'] for c in cards),
                cpu_cores=mean(v for _,v in cpu),cpu_samples=len(cpu),
                cpu_hot_pct=max((p['hot_pct'] for p in host.values() if 'hot_pct' in p),default=None),
                throttle_pct=max((p['throttle_pct'] for p in host.values() if 'throttle_pct' in p),default=None))


def margins(row,config):
    return dict(vram=row['free_mib']/config['reserve_mib']-1,
                cpu=1-row['cpu_cores']/config['cpu_cores'],
                link=1-row['link_s']/config['link_budget_s'])


def decision_rows(folder):
    text={'layout','next_layout','reason','phase'}
    return [{k:(v if k in text else _number(v)) for k,v in row.items()}
            for row in _rows(folder/'decisions.csv')]


def measured(folder,logs,devices,calibration,config,row):
    from study import summarize
    stat=_json(folder/'summary.json')
    summary=summarize(folder)
    x=row['x']
    cfg=_json(folder/'config.json')
    alg=config['algorithm']
    expected=[x[0],x[1],bool(x[2]),x[3],x[4],x[5] or None]
    keys='layout groups pipeline image_transfer gpu_order limit'.split()
    if ([cfg.get(k) for k in keys]!=expected or cfg.get('seed')!=row['seed'] or cfg.get('algorithm')!=alg
        or cfg.get('diagnose') or cfg['mode']!='vla' or cfg.get('single') or cfg.get('envs')!=16
        or cfg.get('batch')!=64 or cfg.get('steps')!=8192 or stat['transitions']!=8192
        or (alg=='ppo' and (cfg['rollout_size'],cfg['epochs'])!=(512,4))
        or (alg=='sac' and (cfg['warmup'],cfg['utd'])!=(1024,'1/4'))
        or stat['updates']!=(512 if alg=='ppo' else 1792) or stat['seconds']<=0
        or not math.isfinite(stat['seconds']) or not (folder/'actor.pt').is_file()):
        raise ValueError('workload mismatch')
    row.update({k:summary.get(k) for k in ('transitions','updates','seconds','rate','host_overlap',
                'p95_collect_ms','queue_wait_s','train_s','sync_s','p95_version_gap','completed','successes')})
    if row.get('policy'):
        if (stat['rolling_policy'],stat['scenario'])!=(row['policy'],row['scenario']):
            raise ValueError('rolling arm mismatch')
        row.update({k:stat[k] for k in ('switches','switch_s','decision_s','delay_s')})
        row['decisions']=decision_rows(folder)
        from opt_contract import check_decisions
        check_decisions(row,alg,config)
    row['upload_mib'],row['link_s']=image_costs(folder,calibration,x,row.get('decisions'))
    row.update(resource_metrics(folder,logs,devices,stat))
    row['margins']=margins(row,config)
    row['ok']=True
    row['feasible']=min(row['margins'].values())>=0
    row['reason']='' if row['feasible'] else '+'.join(k for k,v in row['margins'].items() if v<0)
