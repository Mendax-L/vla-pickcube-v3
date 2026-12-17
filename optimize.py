"""Equal-budget discrete optimizers. No method can read unqueried outcomes."""
import itertools
import math
import random
import numpy as np


def space(layouts, max_groups=4):
    # Flat or pipelined collection only. Split serial is a control, not a tuning variable.
    return list(itertools.product(layouts, [k for k in (1,2,4) if k<=max_groups],
                                  (8,16,32), (8,16,32)))


def kernel(x,y):
    """Placement is categorical. A doubling of batch, K or H is one step."""
    return math.exp(-float(x[0]!=y[0])-.5*sum(math.log2(a/b)**2 for a,b in zip(x[1:],y[1:])))


def ucb(seen,candidates):
    # No fitting to held-out seeds. Fixed kernel/noise, standardized log throughput.
    points=list(seen)
    y=np.log(list(seen.values()))
    y=(y-y.mean())/max(y.std(),.03)
    K=np.array([[kernel(a,b) for b in points] for a in points])
    cross=np.array([[kernel(a,b) for b in candidates] for a in points])
    weights=np.linalg.solve(K+.05*np.eye(len(points)),cross)
    mean=weights.T@y
    sd=np.sqrt(np.maximum(0,1-(weights*cross).sum(axis=0)))
    return candidates[int(np.argmax(mean+1.5*sd))]


def select(method,grid,start,budget,measure,seed=42):
    """measure(x) returns a positive rate; returns an ordered log of unique queries."""
    if start not in grid or not 1<=budget<=len(grid):
        raise ValueError('invalid start or query budget')
    rng=random.Random(seed)
    seen={}
    current=start
    for i in range(budget):
        remaining=[x for x in grid if x not in seen]
        rng.shuffle(remaining)
        if i==0:
            x=start
        elif method=='random':
            x=remaining[0]
        elif method in ('sa','greedy'):
            # Use the same neighborhood for both so the key difference is acceptance.
            x=next((z for z in remaining if sum(a!=b for a,b in zip(current,z))==1),remaining[0])
        elif method=='ucb':
            x=ucb(seen,remaining)
        else:
            raise ValueError(method)
        rate=measure(x)
        if not math.isfinite(rate) or rate<=0:
            raise ValueError('invalid rate')
        seen[x]=rate
        d=math.log(rate/seen[current])
        draw=rng.random()
        if d>=0 or (method=='sa' and draw<math.exp(d/(.12*.8**i))):
            current=x
    return seen
