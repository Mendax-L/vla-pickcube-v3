"""Layer 3/4 portable evidence. No torch or numpy imports, even when rebuilding."""
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
from rolling import FIELDS, POLICIES, Planner, phase_at
from opt_metrics import margins
from dashboard_data import _json

STAGE=re.compile(r'(?:opt_(?:ppo|sac)(?:_r[0-9]{1,6})?|dyn_(?:ppo|sac))')
METHODS=('random','greedy','sa','ucb','cbo','nsga2')
OBJECTIVES=('seconds','energy_j','upload_mib')
ROW_FIELDS=('tag seed mode x policy scenario ok feasible reason process_s transitions updates seconds rate '
            'energy_j upload_mib link_s cpu_cores free_mib margins cards cpu_samples cpu_hot_pct throttle_pct '
            'host_overlap p95_collect_ms queue_wait_s train_s sync_s p95_version_gap completed successes '
            'switches switch_s decision_s delay_s').split()
CONFIG=('algorithm repeats search_seed orders reserve_mib cpu_cores capacity link_budget_s steps batch envs '
        'budget scenarios delay_ms horizon switch_prior_s methods space_size population').split()
STUDY='stage kind algorithm config queries selected pareto verify complete'.split()
CARD_FIELDS='free_mib used_mib util_pct energy_j'.split()
SCHEMA={'OPT':ROW_FIELDS,'WINDOW':FIELDS,'CARD':CARD_FIELDS}


def stage_name(kind,alg,seed):
    if kind=='rolling':
        return 'dyn_'+alg
    return 'opt_'+alg+('' if seed==42 else '_r'+str(seed))


def require(test,message):
    if not test:
        raise ValueError('Optimization evidence: '+message)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def close(a,b):
    return finite(a) and finite(b) and math.isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-6)


def check_decisions(r,alg,config=None):
    decisions=r['decisions']
    require(len(decisions)==16,'16 windows required')
    # Reconstruct the controller using just the observed prefix. Neither the
    # scenario label nor any future window is available to the planner.
    planner=Planner(dict(policy=r['policy'],horizon=config['horizon'],
                         switch_prior_s=config['switch_prior_s'])) if config else None
    target='112' if r['policy']=='fixed_b' else '121'
    expected_t=0.
    for j,d in enumerate(decisions):
        count=32 if alg=='ppo' else (0 if j<2 else 128)
        version=j+1 if alg=='ppo' else max(0,j-1)*16
        require((d['window'],d['transitions'],d['updates'],d['pending'],d['version'])==
                (j+1,512,count,0,version),'window work/version')
        require(d['layout']==target and d['next_layout'] in ('121','112'),'role continuity')
        require(d['phase']==phase_at(r,j,16),'scenario phase')
        require(d['reason'] in ('end','fixed','warmup','bottleneck','calibrate','hold','probe','optimize'),
                'unknown controller decision')
        require(all(finite(d[k]) and d[k]>=0 for k in
                'start_s end_s window_s collect_s learn_s wait_s decision_s switch_s delay_s min_free_mib switch_pred_s'.split()),
                'invalid timing')
        require(d['start_s']+1e-6>=expected_t and d['end_s']>d['start_s']
                and close(d['end_s']-d['start_s'],d['window_s']),'window overlap')
        changed=d['next_layout']!=target
        require(changed==(d['switch_s']>0) and (not changed or
                (not r['policy'].startswith('fixed') and j<15)),'invalid switch')
        if d['phase']!='helper_delay' or target=='112':
            require(d['delay_s']==0,'unexpected workload injection')
        else:
            require(d['delay_s']>0,'missing workload injection')
        if planner:
            step=planner.choose(target,j+1,15-j,d['window_s'],d['collect_s'],d['learn_s'],count)
            require(step==(d['next_layout'],d['reason'],d['horizon']),'decision replay mismatch')
            cost=planner.penalty[target] if r['policy']=='mpc' else 0.
            require(close(cost,d['switch_pred_s']),'switch prediction')
            for role,field in [('121','estimate_a_s'),('112','estimate_b_s')]:
                estimate=planner.forecast(role,1)
                require(d[field] is None if estimate is None else close(d[field],estimate),
                        'forecast mismatch')
            if changed:
                planner.observe_switch(target,d['switch_s'])
        target=d['next_layout']
        expected_t=d['end_s']+d['decision_s']+d['switch_s']
    require(expected_t<=r['seconds']+1e-5,'timing exceeds application window')
    require(r['switches']==sum(d['layout']!=d['next_layout'] for d in decisions),'switch count')
    for k in ('switch_s','decision_s','delay_s'):
        require(close(r[k],sum(d[k] for d in decisions)),'aggregate '+k)


def dominates(a,b):
    return all(a[k]<=b[k] for k in OBJECTIVES) and any(a[k]<b[k] for k in OBJECTIVES)


def frontier(rows):
    rows=[r for r in rows if r['feasible']]
    return [r['tag'] for r in rows if not any(dominates(q,r) for q in rows)]


def validate(s):
    cfg=s['config']
    alg=s['algorithm']
    search=s['kind']=='search'
    require(alg in ('sac','ppo') and cfg['algorithm']==alg and s['kind'] in ('search','rolling')
            and STAGE.fullmatch(s['stage']) and s['stage']==stage_name(s['kind'],alg,cfg['search_seed']),'stage')
    require((cfg['steps'],cfg['envs'],cfg['batch'])==(8192,16,64)
            and all(finite(cfg[k]) and cfg[k]>0 for k in ('cpu_cores','link_budget_s','reserve_mib','repeats'))
            and (cfg['orders'][0]=='0123' and len(set(cfg['orders']))==2)
            and all(sorted(order)==list('0123') for order in cfg['orders']),'protocol')
    require(cfg['methods']==list(METHODS if search else POLICIES) and
            set(cfg['scenarios'])<=set(('natural','shift')),'methods or scenarios')
    if search:
        require(4<=cfg['budget']<=cfg['space_size'] and cfg['space_size']==(36 if alg=='ppo' else 108)
                and cfg['search_seed'] not in range(101,101+cfg['repeats']),'budget or seed overlap')
    else:
        require(bool(cfg['scenarios']) and type(cfg['horizon']) is int and 1<=cfg['horizon']<=32
                and finite(cfg['switch_prior_s']) and cfg['switch_prior_s']>=0
                and finite(cfg['delay_ms']) and 0<cfg['delay_ms']<=10000,'rolling parameters')
    index={}
    for r in s['trials']:
        t=r['tag']
        require(re.fullmatch('[A-Za-z0-9_-]{1,100}',t) and t not in index,'duplicate or unsafe tag')
        index[t]=r
        l,k,p,dtype,o,h=r['x']
        require(l in ('211','121','112') and (k,p) in ((1,0),(2,0),(2,1))
                and dtype in ('fp32','uint8') and o in cfg['orders']
                and h in ((0,) if alg=='ppo' else (8,16,32)),'point')
        require(finite(r['process_s']) and r['process_s']>0 and
                r['mode'] in ('verify','screen') and type(r['ok']) is bool and type(r['feasible']) is bool
                and re.fullmatch('[a-zA-Z0-9_+.-]{0,96}',r['reason']),'trial status')
        if r['mode']=='screen':
            require(search and r['seed']==cfg['search_seed'],'screen seed')
        else:
            require(r['seed'] in range(101,101+cfg['repeats']),'verification seed')
        if not search:
            require(r['x']==['121',2,1,'uint8','0123',0 if alg=='ppo' else 16] and
                    r['policy'] in POLICIES and r['scenario'] in cfg['scenarios'],'rolling controls')
        if not r['ok']:
            require(not r['feasible'] and not r.get('decisions'),'invalid trial marked feasible')
            continue
        require(r['transitions']==8192 and r['updates']==(512 if alg=='ppo' else 1792)
                and all(finite(r[key]) and r[key]>0 for key in (*OBJECTIVES,'process_s','link_s'))
                and close(r['rate'],8192/r['seconds']),'workload totals')
        require(len(r['cards'])==4 and all(finite(c[k]) and c[k]>=0
                for c in r['cards'] for k in ('free_mib','used_mib','energy_j'))
                and all(c['energy_j']>0 for c in r['cards']) and finite(r['cpu_cores']) and r['cpu_cores']>=0
                and close(sum(c['energy_j'] for c in r['cards']),r['energy_j'])
                and r['free_mib']==min(c['free_mib'] for c in r['cards']),'device totals')
        m=margins(r,cfg)
        require(set(m)==set(r['margins']) and all(close(m[k],r['margins'][k]) for k in m)
                and r['feasible']==(min(m.values())>=0),'constraint classification')
        if not search:
            require(r.get('decisions') and all(d['min_free_mib']>=cfg['reserve_mib']
                    for d in r['decisions']),'missing decisions or failed memory guard')
            check_decisions(r,alg,cfg)
    if search:
        require(set(s['queries'])<=set(METHODS) and set(s['selected'])<=set(s['queries'])|{'fixed'}
                and set(s['pareto'])==set(s['queries']),'query methods')
        if s['complete']:
            require(set(s['queries'])==set(METHODS) and 'fixed' in s['selected'],'missing method')
        for method,tags in s['queries'].items():
            rows=[index[t] for t in tags]
            require(len(rows)==cfg['budget']==len({tuple(r['x']) for r in rows})
                    and all(r['mode']=='screen' for r in rows),'query budget')
            require(rows[0]['x']==['211',1,0,'fp32','0123',0 if alg=='ppo' else 16]
                    and s['selected'].get('fixed',tags[0])==tags[0],'unequal start')
            require(set(s['pareto'][method])==set(frontier(rows)),'Pareto membership')
            winner=min((r for r in rows if r['feasible']),key=lambda r:tuple(r[k] for k in OBJECTIVES),
                       default={})
            require(s['selected'].get(method)==winner.get('tag'),'winner mismatch')
    else:
        require(not s['queries'] and not s['selected'] and not s['pareto'],'rolling history')
    if s['complete']:
        expected=set(s['selected']) if search else {sc+'/'+p for sc in cfg['scenarios'] for p in POLICIES}
        require(set(s['verify'])==expected,'missing confirmation arm')
    for arm,tags in s['verify'].items():
        used=set()
        for t in tags:
            r=index[t]
            require(r['mode']=='verify' and r['seed'] not in used,'duplicate validation seed')
            used.add(r['seed'])
            if search:
                require(index[s['selected'][arm]]['x']==r['x'],'different validation point')
            else:
                require(arm==r['scenario']+'/'+r['policy'],'mixed rolling comparison')
        require(not s['complete'] or len(used)==cfg['repeats'],'missing verification seed')
    return index


def discover(root):
    studies=[]
    for folder in sorted(Path(root).iterdir()):
        if not STAGE.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        s=_json(folder/'study.json')
        require(s and folder.name==s['stage'],'missing study ledger '+folder.name)
        validate(s)
        studies.append(s)
    return studies


def pack(s):
    # Keep a fixed field allowlist. No subprocess commands, paths, PIDs or logs.
    validate(s)
    out={k:s[k] for k in STUDY}
    out['config']={k:s['config'][k] for k in CONFIG if k in s['config']}
    rows=[]
    windows=[]
    for i,r in enumerate(s['trials']):
        info=dict(r)
        if r.get('cards'):
            info['cards']=[[c.get(k) for k in CARD_FIELDS] for c in r['cards']]
        rows.append([info.get(k) for k in ROW_FIELDS])
        if r.get('decisions'):
            windows.append([i,[[d.get(k) for k in FIELDS] for d in r['decisions']]])
    return out,rows,windows


def unpack(block):
    head,rows,windows=block
    s=dict(head,trials=[])
    for line in rows:
        r={k:v for k,v in zip(ROW_FIELDS,line,strict=True) if v is not None}
        if 'cards' in r:
            r['cards']=[dict(zip(CARD_FIELDS,c,strict=True)) for c in r['cards']]
        s['trials'].append(r)
    for i,ds in windows:
        require(type(i) is int and 0<=i<len(rows) and 'decisions' not in s['trials'][i],'duplicate decisions')
        s['trials'][i]['decisions']=[dict(zip(FIELDS,d,strict=True)) for d in ds]
    validate(s)
    return s


def paired(s):
    index=validate(s)
    arms={arm:{index[t]['seed']:index[t] for t in tags if index[t]['feasible']}
          for arm,tags in s['verify'].items()}
    for arm,observed in sorted(arms.items()):
        refs=['fixed','random','ucb'] if s['kind']=='search' else [
            arm.split('/')[0]+'/'+p for p in ('fixed_a','fixed_b','reactive','mpc_zero')]
        for ref in refs:
            if ref==arm or ref not in arms:
                continue
            base=arms[ref]
            seeds=sorted(observed.keys() & base.keys())
            if not seeds:
                continue
            gain=[100*(observed[i]['rate']/base[i]['rate']-1) for i in seeds]
            energy=[100*(1-observed[i]['energy_j']/base[i]['energy_j']) for i in seeds]
            yield dict(stage=s['stage'],reference=ref,candidate=arm,n=len(seeds),seeds=' '.join(map(str,seeds)),
                       gain_pct=mean(gain),sd_pp=stdev(gain) if len(gain)>1 else None,
                       saved_s=mean(base[i]['seconds']-observed[i]['seconds'] for i in seeds),
                       energy_saved_pct=mean(energy),
                       upload_saved_pct=mean(100*(1-observed[i]['upload_mib']/base[i]['upload_mib']) for i in seeds),
                       same_trials=sum(observed[i]['tag']==base[i]['tag'] for i in seeds))


def search_stats(s):
    idx=validate(s)
    pool=frontier([r for r in idx.values() if r['mode']=='screen'])
    for method,tags in s['queries'].items():
        best=None
        feasible=0
        for i,t in enumerate(tags,1):
            r=idx[t]
            if r['feasible']:
                feasible+=1
                best=max(best or 0,r['rate'])
            yield dict(stage=s['stage'],method=method,query=i,tag=t,feasible_count=feasible,
                       best_rate=best,covered=sum(k in pool for k in tags[:i]),pool_front_size=len(pool),
                       charged_gpu_s=sum(4*idx[z]['process_s'] for z in tags[:i]))


def write_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_outputs(dest,studies):
    if not studies:
        return
    from optimization_view import render
    dest=Path(dest)
    trials,decisions,stats,pairs=[],[],[],[]
    report=['# 智能优化实验附录','','[交互式搜索与滚动调度看板](optimization.html)','',
            '每个阶段独立计量。只比较工作量核验通过且双方均满足约束的相同种子。缺项与失败保留在运行表中。能耗由整卡功率积分估计，链路服务时间为模型估计。','']
    for s in studies:
        idx=validate(s)
        stage=s['stage']
        report.extend(['## '+stage,'',f"有效测量 {sum(r['ok'] for r in idx.values())}/{len(idx)} 次，满足全部约束 {sum(r['feasible'] for r in idx.values())} 次。唯一运行共预留 {sum(r['process_s'] for r in idx.values())*4:.1f} 卡秒。",''])
        for t,r in idx.items():
            trials.append(dict(stage=stage,**{k:json.dumps(r[k],separators=(',',':')) if isinstance(r.get(k),(list,dict))
                                               else r.get(k) for k in ROW_FIELDS}))
            decisions.extend(dict(stage=stage,tag=t,**{k:d.get(k) for k in FIELDS}) for d in r.get('decisions',[]))
        if s['kind']=='search':
            curves=list(search_stats(s))
            stats+=curves
            report+=['| 搜索方法 | 可行次数 / 预算 | 最佳条/s | 覆盖合并前沿 | 计费卡秒 |','|---|---:|---:|---:|---:|']
            for c in curves:
                if c['query']==s['config']['budget']:
                    rate='—' if c['best_rate'] is None else f"{c['best_rate']:.2f}"
                    report.append(f"| {c['method']} | {c['feasible_count']}/{c['query']} | {rate} | {c['covered']}/{c['pool_front_size']} | {c['charged_gpu_s']:.1f} |")
            report+=['','覆盖率的分母为本轮各方法已测可行点合并后的非支配集合。没有可行点时覆盖率未定义。','']
        else:
            report+=['| 场景与策略 | 可行次数 / 尝试 | 平均切换次数 | 平均切换 ms | 平均决策 ms |','|---|---:|---:|---:|---:|']
            for arm,tags in s['verify'].items():
                rows=[idx[t] for t in tags if idx[t]['feasible']]
                values=[f"{mean(r[k]*m for r in rows):.2f}" if rows else '—'
                        for k,m in [('switches',1),('switch_s',1000),('decision_s',1000)]]
                report.append(f"| {arm} | {len(rows)}/{len(tags)} | "+' | '.join(values)+' |')
            report+=['','shift 为人工干预，natural 为无注入对照。计时已包含实际决策、等待和切换。','']
        rows=list(paired(s))
        pairs+=rows
        report+=['| 基线 | 候选 | 配对数 | 吞吐增幅 | 省时 s | 节能 |','|---|---|---:|---:|---:|---:|']
        for row in rows:
            if row['reference']=='fixed' or row['reference'].endswith('/fixed_a') or row['candidate'].endswith('/mpc') or row['candidate']=='cbo':
                report.append(f"| {row['reference']} | {row['candidate']} | {row['n']} | {row['gain_pct']:+.2f}% | {row['saved_s']:+.3f} | {row['energy_saved_pct']:+.2f}% |")
        if not rows:
            report+=['| — | 暂无有效配对 | — | — | — | — |']
        report.append('')
    write_csv(dest/'optimization-trials.csv',trials)
    write_csv(dest/'optimization-pairs.csv',pairs)
    write_csv(dest/'optimization-queries.csv',stats)
    write_csv(dest/'decisions.csv',decisions)
    (dest/'optimization-data.json').write_text(json.dumps({'studies':studies},ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (dest/'optimization.html').write_text(render({'studies':studies}),encoding='utf-8')
    (dest/'optimization-results.md').write_text('\n'.join(report),encoding='utf-8')
