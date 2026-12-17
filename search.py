"""Real black-box search. Same unique trial budget for random and annealing."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['vla','mani-zero','toy'],default='vla')
    p.add_argument('--checkpoint')
    p.add_argument('--budget',type=int,default=6)
    p.add_argument('--steps',type=int,default=8192)
    p.add_argument('--warmup',type=int,default=1024)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--utd',default='1/4')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.mode=='vla' and not args.checkpoint:
        p.error('missing checkpoint')
    layouts=['111'] if args.mode=='toy' else ['211','121','112']
    grid=list(itertools.product(layouts,[4,8,16],[8,16,32]))
    if not 1<=args.budget<=len(grid) or args.repeats<2:
        p.error('invalid budget or repeats')
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.out/'results.csv'
    path.write_text('tag,seed,layout,envs,limit,rate,updates,seconds\n')

    def trial(x,seed,tag):
        layout,n,limit=x
        run=args.out/tag
        cmd=[sys.executable,str(Path(__file__).with_name('train.py')),str(run),
            '--mode',args.mode,'--seed',str(seed),'--layout',layout,'--envs',str(n),
            '--limit',str(limit),'--steps',str(args.steps),'--warmup',str(args.warmup),
            '--batch',str(args.batch),'--utd',args.utd]
        if args.checkpoint:
            cmd.extend(['--checkpoint',args.checkpoint,'--algorithm','sac'])
        print(tag,x,seed,flush=True)
        with (args.out/(tag+'.log')).open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        rec=json.loads((run/'summary.json').read_text())
        # Entire fixed workload, including replay warmup and outstanding updates.
        score=rec['transitions']/rec['seconds']
        with path.open('a',newline='') as f:
            csv.writer(f).writerow([tag,seed,*x,score,rec['updates'],rec['seconds']])
        return score

    def tune(sa):
        rng=random.Random(42)
        x=(layouts[0],8,16)
        scores={}
        for i in range(args.budget):
            remaining=[c for c in grid if c not in scores]
            if not i:
                y=x
            elif sa:
                near=[c for c in remaining if sum(a!=b for a,b in zip(c,x))==1]
                y=rng.choice(near or remaining)
            else:
                y=rng.choice(remaining)
            scores[y]=trial(y,42,('sa' if sa else 'random')+str(i))
            delta=math.log(scores[y]/scores[x])
            if delta>=0 or rng.random()<math.exp(delta/(.12*.8**i)):
                x=y
        return max(scores,key=scores.get)

    picks={'sa':tune(True),'random':tune(False)}
    picks.update({key:(key,8,16) for key in layouts})
    rates={k:[] for k in picks}
    for seed in range(101,101+args.repeats):
        order=list(picks)
        random.Random(seed).shuffle(order)
        for key in order:
            rates[key].append(trial(picks[key],seed,key+'_'+str(seed)))
    result={}
    for k,r in rates.items():
        gains=[100*(x/y-1) for x,y in zip(r,rates[layouts[0]])]
        result[k]=dict(configuration=picks[k],rates=r,mean=statistics.mean(r),
                       gain_pct=statistics.mean(gains),sd_pct=statistics.stdev(gains))
    (args.out/'comparison.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
