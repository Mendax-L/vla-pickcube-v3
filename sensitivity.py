"""Matched workload test with constant single-card learner service time."""
from virtual_study import finish,dump
from pathlib import Path
root=Path('checks/virtual')
root.mkdir(exist_ok=True,parents=True)
def times(p):
    loads=(.4,.65,5.6*p,5.6*(1-p))
    return [finish((layout,4,32,8),loads) for layout in ('121','112')]
def compare(p):
    a,b=times(p)
    return dict(replay_pct=100*p,one_training_gpu=a,two_training_gpus=b,saving_pct=100*(1-b/a))
if __name__=='__main__':
    low,high=0.,1.
    for i in range(40):
        mid=(low+high)/2
        if compare(mid)['saving_pct']>0:
            low=mid
        else:
            high=mid
    print('break even',compare(mid))
    dump(root/'sensitivity.csv',[compare(p) for p in sorted([i/100 for i in range(101)]+[.2/5.6,4.7/5.6,mid])])
