"""CPU checks for scheduling, true next-state handling and update conservation."""
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import torch

from backend import Groups
from train import parse,run,write_timeline


class PipelineTests(unittest.TestCase):
    def test_overlap_and_reset(self):
        # Block the second simulation until inference starts on group zero.
        # This would time out in the serial implementation.
        started,release=Event(),Event()
        class Env:
            def __init__(self,g):
                self.g=g

            def step(self,action):
                if self.g:
                    started.set()
                    if not release.wait(5):
                        raise RuntimeError('group zero inference did not start')
                return (action,action[:,0],torch.tensor([False,False]),
                        torch.tensor([self.g==0,False]),torch.tensor([False,False]))

            def reset(self,mask):
                return torch.full((2,1),-1.)

            def close(self):
                pass

        def encode(obs):
            if obs[0,0]==0:
                self.assertTrue(started.wait(5))
                release.set()
            return obs

        events=[]
        def record(g,stage,begin,end,n,d):
            events.append((0,g,stage,begin,end,n,0,d))
        actions=torch.arange(4,dtype=torch.float32)[:,None]
        with contextlib.closing(Groups(Env,2,True)) as groups:
            _,ns,_,tr,_,following=groups.advance(actions,encode,record)
        torch.testing.assert_close(ns,actions)
        self.assertEqual(tr.tolist(),[True,False,False,False])
        self.assertEqual(following[:,0].tolist(),[-1.,1.,2.,3.])
        with TemporaryDirectory() as d:
            r=write_timeline(Path(d),events,0.)
        self.assertGreater(r['rollout_overlap_s'],0)
        self.assertEqual(r['reset_infer_samples'],2)

    def test_toy_equivalence_and_counts(self):
        def execute(out,args):
            command=['train.py',str(out),'--envs','8','--steps','256',
                     '--warmup','64','--batch','32','--limit','6',*args]
            with patch('sys.argv',command),contextlib.redirect_stdout(io.StringIO()):
                run(parse())
            summary=json.loads((out/'summary.json').read_text())
            with (out/'timeline.csv').open() as f:
                events=list(csv.DictReader(f))
            with (out/'trace.csv').open() as f:
                trace=list(csv.DictReader(f))
            return summary,events,trace

        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for g in (2,4):
                args=['--base-only','--groups',str(g)]
                serial,_,_=execute(root/f's{g}',args)
                parallel,events,trace=execute(root/f'p{g}',args+['--pipeline'])
                for key in ('episodes','successes','mean_step_reward','reset_infer_samples'):
                    self.assertEqual(serial[key],parallel[key])
                self.assertEqual(serial['rollout_overlap_s'],0.)
                self.assertFalse(any(int(x['high_trigger']) for x in trace))
                self.assertEqual(sum(e['stage']=='step' for e in events),32*g)
                for j in range(g):
                    steps=[e for e in events if int(e['group'])==j and e['stage']=='step']
                    infer=[e for e in events if int(e['group'])==j and e['stage']=='infer']
                    self.assertEqual(len(steps),len(infer))
                    for i,(s,v) in enumerate(zip(steps,infer)):
                        self.assertEqual(int(v['cycle']),i)
                        self.assertLessEqual(float(s['end_s']),float(v['start_s']))
                        if i:
                            self.assertLessEqual(float(infer[i-1]['end_s']),float(s['start_s']))
            for i,args in enumerate([[],['--groups','2','--pipeline']]):
                result,events,trace=execute(root/f'train{i}',args)
                self.assertEqual(result['updates'],48)
                self.assertEqual(sum(e['stage']=='learn' for e in events),48)
                self.assertEqual(int(trace[-1]['pending']),0)
                self.assertTrue(any(int(x['high_trigger']) for x in trace))
                self.assertEqual([int(x['inserted']) for x in trace],list(range(8,257,8)))


if __name__=='__main__':
    unittest.main()
