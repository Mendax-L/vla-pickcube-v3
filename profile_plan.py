"""Estimate the pipelined schedule from serial traces, then score on other seeds."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


def critical(sim, infer, pipeline):
    """Two ordered stages, one server each; a barrier after the last group."""
    if not pipeline:
        return sum(sim)+sum(infer)
    s=g=0.
    for step,action in zip(sim,infer,strict=True):
        s+=step
        g=max(g,s)+action
    return g


def replay(events,k,pipeline):
    """Reflect the actual queue capacity of two and charge recorded update bursts."""
    initial=0.
    cycles=defaultdict(lambda:defaultdict(float))
    for row in events:
        i,group,op=int(row['cycle']),int(row['group']),row['stage']
        dt=float(row['end_s'])-float(row['start_s'])
        if op=='init':
            initial+=dt
        else:
            cycles[i][group,op]+=dt
    producer=initial
    learner=0.
    popped=[]
    for i in range(len(cycles)):
        c=cycles[i]
        if any((j,op) not in c for j in range(k) for op in ('step','infer')):
            raise ValueError('incomplete group trace')
        sim=[c[j,'step'] for j in range(k)]
        inf=[c[j,'infer']+c[j,'reset_infer'] for j in range(k)]
        producer+=c[-1,'act']+critical(sim,inf,pipeline)
        # Cannot enqueue item i until item i-2 has been taken off the queue.
        if i>=2:
            producer=max(producer,popped[i-2])
        popped.append(max(learner,producer))
        learner=popped[-1]+c[-1,'sample']+c[-1,'learn']
    return learner


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plan(root):
    rows=read(root/'measurements.csv')
    if any(r.get('algorithm')=='ppo' for r in rows):
        raise ValueError('Replay model applies to SAC or pure collection only. See rounds.csv for PPO.')
    sets=sorted({int(x['seed']) for x in rows})
    if len(sets)<2 or not all('-whole-' in x['tag'] or '-split-' in x['tag'] or '-pipe-' in x['tag'] for x in rows):
        raise ValueError('Use rollout, closed or placement with at least 2 seeds.')
    estimated={}
    # Read only the first seed's unpipelined service times when making the choice.
    for r in rows:
        if int(r['seed'])!=sets[0] or r['pipeline']=='True':
            continue
        events=read(root/r['tag']/'timeline.csv')
        tag=r['tag'].rsplit('-',1)[0]
        k=int(r['groups'])
        estimated[tag]=replay(events,k,False)
        if k==2:
            estimated[tag.replace('-split','-pipe')]=replay(events,k,True)
    choice=min(estimated,key=estimated.get)
    actual={}
    for tag in estimated:
        observations=[float(r['seconds']) for r in rows
                      if int(r['seed'])!=sets[0] and r['tag'].rsplit('-',1)[0]==tag]
        if len(observations)!=len(sets)-1:
            raise ValueError('missing validation run')
        actual[tag]=mean(observations)
    best=min(actual,key=actual.get)
    result=dict(mode=rows[0]['mode'],profile_seed=sets[0],validation_seeds=sets[1:],
        selected=choice,observed_fastest=best,predicted_seconds=estimated,
        measured_mean_seconds=actual,
        error_pct={k:100*(estimated[k]/actual[k]-1) for k in estimated},
        excess_time_pct=100*(actual[choice]/actual[best]-1))
    (root/'profile_plan.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('folder',type=Path)
    print(json.dumps(plan(p.parse_args().folder),indent=2))
