"""Synthetic evidence for server-side contract tests. Does not use a GPU."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from opt_contract import (METHODS, frontier, pack, paired, search_stats, unpack, validate)
from opt_metrics import energy, margins
from results_txt import export, load, rebuild
from rolling import FIELDS, POLICIES


def example(rolling):
    cfg = dict(algorithm='ppo', repeats=1, search_seed=42, orders=['0123','0132'],
               reserve_mib=4096, cpu_cores=8, capacity=12, link_budget_s=1.,
               steps=8192, batch=64, envs=16, budget=0 if rolling else 4,
               scenarios=['natural'] if rolling else [], delay_ms=2, horizon=3,
               switch_prior_s=.01, methods=list(POLICIES if rolling else METHODS))
    s = dict(stage='dyn_ppo' if rolling else 'opt_ppo',
             kind='rolling' if rolling else 'search', algorithm='ppo', config=cfg,
             trials=[], queries={}, selected={}, pareto={}, verify={}, complete=False)

    def trial(tag, x, seconds, screen=False):
        row = dict(tag=tag, seed=42 if screen else 101, mode='screen' if screen else 'verify',
                   x=x, ok=True, feasible=True, reason='', seconds=seconds, process_s=seconds+3,
                   transitions=8192, updates=512, rate=8192/seconds, energy_j=400.,
                   cards=[dict(free_mib=8192,used_mib=1200,energy_j=100,util_pct=50) for _ in range(4)],
                   cpu_cores=4, link_s=.5, free_mib=8192, upload_mib=400.)
        row['margins']=margins(row,cfg)
        s['trials'].append(row)
        return row

    if rolling:
        r=trial('natural-fixed_a-101',['121',2,1,'uint8','0123',0],32.)
        r.update(policy='fixed_a',scenario='natural',switches=0,switch_s=0.,
                 decision_s=0.,delay_s=0.,decisions=[])
        for i in range(16):
            d=dict.fromkeys(FIELDS)
            d.update(window=i+1,start_s=2*i,end_s=2*(i+1),window_s=2.,transitions=512,
                     updates=32,version=i+1,pending=0,layout='121',next_layout='121',
                     phase='natural',reason='fixed' if i<15 else 'end',horizon=0,
                     collect_s=1,learn_s=1,wait_s=0,decision_s=0,switch_s=0,
                     delay_s=0,min_free_mib=8192,switch_pred_s=0,estimate_a_s=2. if i else None)
            r['decisions'].append(d)
        s['verify']['natural/fixed_a']=[r['tag']]
    else:
        cfg.update(space_size=36,population=4)
        rows=[trial('screen-'+str(i),[l,1,0,'fp32',o,0],40.-i,True)
              for i,(l,o) in enumerate([('211','0123'),('121','0123'),('112','0123'),('112','0132')])]
        s['queries']['cbo']=[r['tag'] for r in rows]
        s['pareto']['cbo']=frontier(rows)
        for arm, t in [('fixed',rows[0]), ('cbo',rows[-1])]:
            s['selected'][arm]=t['tag']
            point=trial('verify-'+arm,t['x'],t['seconds'])
            s['verify'][arm]=[point['tag']]
    return s


class Evidence(unittest.TestCase):
    def test_energy(self):
        self.assertAlmostEqual(energy([(t,100) for t in range(4)],.5,2.5),200.)
        self.assertAlmostEqual(energy([(t,20*t+10) for t in range(4)],.5,2.5),80.)
        with self.assertRaises(ValueError):
            energy([(0,100),(1,100),(5,100)],0,5)
        with self.assertRaises(ValueError):
            energy([(0,None),(1,100)],0,1)

    def test_window_tampering(self):
        for k,v in [('version',42),('layout','112'),('pending',1),('min_free_mib',30),
                    ('delay_s',.1),('switch_s',1),('end_s',100),('estimate_a_s',6),
                    ('horizon',3),('reason','probe')]:
            with self.subTest(k=k):
                s=example(True)
                s['trials'][0]['decisions'][8][k]=v
                with self.assertRaises(ValueError):
                    validate(s)

    def test_search_ledger(self):
        s=unpack(pack(example(False)))
        self.assertEqual(list(search_stats(s))[-1]['covered'],1)
        pair=next(paired(s))
        self.assertAlmostEqual(pair['gain_pct'],100*(40/37-1))
        self.assertEqual(pair['saved_s'],3.)
        self.assertIsNone(pair['sd_pp'])
        for key, bad in [('selected','screen-1'), ('pareto',['screen-2']),
                         ('verify',['verify-fixed']), ('queries',['screen-0']*4)]:
            with self.subTest(key=key):
                s=example(False)
                s[key]['cbo']=bad
                with self.assertRaises(ValueError):
                    validate(s)

    def test_partial_and_manual_exclusion(self):
        with tempfile.TemporaryDirectory() as box:
            top=Path(box)
            root=top/'runs'
            for s in [example(False),example(True)]:
                folder=root/s['stage']
                folder.mkdir(parents=True)
                (folder/'study.json').write_text(json.dumps(s),encoding='utf-8')
            target=top/'results.txt'
            data=export(root,target)
            self.assertEqual(data,load(target))
            self.assertEqual(data['info']['status'],'REVIEW')
            self.assertEqual(data['info']['optimization_trials'],7)
            self.assertEqual(data['info']['rolling_windows'],16)
            dest=rebuild(data,top/'recovered')
            with (dest/'decisions.csv').open(encoding='utf-8') as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            self.assertTrue((dest/'optimization.html').is_file())
            (root/'manifest.json').write_text(json.dumps(dict(excluded_runs=['opt_ppo/screen-2'])))
            revised=export(root,target,force=True)
            search=next(st for st in revised['studies'] if st['kind']=='search')
            self.assertEqual(list(paired(search)),[])


if __name__=='__main__':
    unittest.main()
