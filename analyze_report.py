"""Recompute the CPU report from timeline intervals, with all durations in ms."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent / 'checks'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def union_ms(spans):
    # Sweeping the union avoids counting overlap twice.
    end = total = 0.
    for a,b in sorted(spans):
        assert 0 <= a <= b
        total += max(0., b - max(a,end))
        end = max(end,b)
    return total*1000


def trial(folder):
    stats = json.loads((folder/'summary.json').read_text())
    trace = read(folder/'trace.csv')[-1]
    events = read(folder/'timeline.csv')
    assert stats['mode']=='toy'
    assert stats['transitions']==int(trace['inserted'])==1024
    assert int(trace['pending'])==0
    assert int(trace['updates'])==stats['updates']==(0 if stats['evaluation'] else 224)
    def intervals(*stages):
        return [(float(e['start_s']),float(e['end_s'])) for e in events if e['stage'] in stages]
    s,g = intervals('step'),intervals('infer','reset_infer')
    total = stats['seconds']*1000
    sim,inf,covered = union_ms(s),union_ms(g),union_ms(s+g)
    overlap = sim+inf-covered
    assert abs(overlap-1000*stats['rollout_overlap_s']) < 1e-5
    assert all(0<=a<=b<=stats['seconds'] for a,b in s+g)
    learn = intervals('learn')
    train = union_ms(learn)
    assert abs(train-1000*float(trace['train_s'])) < 1e-5
    # Learner service can overlap with both S and G. Never add train_ms to covered_ms.
    return dict(total_ms=total,step_ms=sim,infer_ms=inf,overlap_ms=overlap,
                outside_ms=total-covered,covered_ms=covered,
                overlap_pct=100*overlap/min(sim,inf),train_ms=train,
                outside_train_ms=total-train,sample_ms=1000*float(trace['sample_s']),
                queue_wait_ms=1000*float(trace['wait_s']),
                reset_extra=stats['reset_infer_samples'],episodes=stats['episodes'])


def analyze(root):
    data = {}
    for folder in sorted(root.glob('111-*-*')):
        if folder.is_dir():
            _,tag,seed = folder.name.split('-')
            data.setdefault(tag,{})[seed]=trial(folder)
    averages={t:{k:mean(x[k] for x in trials.values()) for k in next(iter(trials.values()))}
              for t,trials in data.items()}
    diffs={k:averages['pipe'][k]-averages['split'][k] for k in averages['pipe']}
    gains = {}
    assert all(set(t)==set(data['whole']) for t in data.values())
    for ref,target in [('whole','split'),('whole','pipe'),('split','pipe')]:
        rates={i:100*(x['total_ms']/data[target][i]['total_ms']-1)
               for i,x in data[ref].items()}
        gains[target+'_vs_'+ref] = dict(paired_pct=rates,mean_pct=mean(rates.values()),
                sd_pct_points=stdev(rates.values()),median_pct=median(rates.values()))
    return dict(trials=data,means=averages,pipe_minus_split=diffs,gains=gains)


if __name__=='__main__':
    report={name:analyze(ROOT/name) for name in ('rollout','closed')}
    (ROOT/'report_stats.json').write_text(json.dumps(report,indent=2)+'\n')
    for key,row in report.items():
        print(key)
        for tag,values in row['means'].items():
            print(tag,{k:round(v,4) for k,v in values.items()})
        print('differences',{k:round(v,4) for k,v in row['pipe_minus_split'].items()})
        print('gain',row['gains'])
