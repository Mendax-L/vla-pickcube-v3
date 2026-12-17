"""Four-device scheduling model; all time parameters are synthetic. No GPU required."""
import csv
import statistics as stats
import random
import math
from pathlib import Path
from optimize import space,select

# s, g, r, l. Normalized time units, intentionally not fitted to any accelerator.
SCENARIOS={'simulation':(1.2,.65,.2,.9),'inference':(.4,1.95,.2,.9),
           'training':(.4,.65,.2,5.4),'replay':(.4,.65,4.7,.9)}
BASE=('211',1,16,16)
GRID=space(['211','121','112'],4)
N,W=8192,1024

def finish(x,loads):
    layout,k,e,h=x
    ns,ng,nl=map(int,layout)
    s,g,r,l=loads
    b=e//k
    S=1.2+s*b/(1 if ns==1 else 1.6)+.02*b
    G=.9+g*b/(1 if ng==1 else 1.5)
    # A collection barrier after K groups; no overlap between adjacent vector rounds.
    C=S+G+(k-1)*max(S,G)
    L=r+l/(1 if nl==1 else 1.25)
    u=0
    tprod=tlearn=0.
    pop=[0.,0.]
    for i in range(N//e):
        # Enqueue a batch after space in the 2-slot queue becomes available.
        tprod=max(tprod+C,pop[i%2])
        start=max(tprod,tlearn)
        pop[i%2]=start
        allowed=max(0,(i+1)*e-W)//4
        debt=allowed-u
        # Match train.py including high watermark and terminal drain.
        n=debt if (i+1)*e==N else (debt-h//2 if debt>=h else min(1,debt))
        u+=n
        tlearn=start+n*L
    assert u==1792
    return round(tlearn,8)


def dump(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(random_start=False,sigma=0.):
    out=Path('checks/virtual') / ('random_start' if random_start else f'noise{int(100*sigma)}' if sigma else '.')
    out.mkdir(parents=True,exist_ok=True)
    raw=[]; summary=[]; detail=[]; oracle=[]
    for name,loads in SCENARIOS.items():
        t={x:finish(x,loads) for x in GRID}
        for x,v in t.items():
            raw.append(dict(scenario=name,layout=x[0],groups=x[1],envs=x[2],limit=x[3],time_units=v))
        best=min(t.values())
        x=min(t,key=t.get)
        record=dict(scenario=name,base=t[BASE],best=best,example=x,
                    joint_optima=sum(abs(v-best)<1e-8 for v in t.values()),
                    saving_pct=100*(1-best/t[BASE]))
        for layout in ['211','121','112']:
            record['best_'+layout]=min(v for y,v in t.items() if y[0]==layout)
        oracle.append(record)
        for method in ['random','greedy','sa','ucb']:
            errors=[]
            for seed in range(100):
                first=random.Random(1000+seed).choice(GRID) if random_start else BASE
                # Same per-point observation errors for all optimizers, clean times for scoring.
                noise=random.Random(2000+seed)
                observations={x:N/t[x]*math.exp(noise.gauss(0,sigma)) for x in GRID}
                queried=select(method,GRID,first,8,observations.__getitem__,seed)
                x=max(queried,key=queried.get)
                gap=100*(t[x]/best-1)
                errors.append(gap)
                detail.append(dict(scenario=name,method=method,seed=seed,selected=x,gap_pct=gap,
                                   query_sequence=list(queried)))
            summary.append(dict(scenario=name,method=method,mean_gap_pct=stats.mean(errors),
                                sd_gap_pct=stats.stdev(errors),within_5_pct=sum(x<=5 for x in errors)))
    for file,rows in [('grid',raw),('oracle',oracle),('search',detail),('summary',summary)]:
        dump(out/(file+'.csv'),rows)
    for method in ['random','greedy','sa','ucb']:
        rows=[row for row in summary if row['method']==method]
        print(method,'mean gap',stats.mean(row['mean_gap_pct'] for row in rows),
              'within 5%',stats.mean(row['within_5_pct'] for row in rows))

if __name__=='__main__':
    run()
    run(True)
    run(sigma=.05)
    run(sigma=.10)
