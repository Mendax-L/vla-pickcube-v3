"""Server-side checks of pooling, seed barriers, accounting and TXT v2."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from fast_study import Campaign, measurement_logs, in_matrix, targets_for
from dashboard_data import _rows
from results_txt import checked_pairs, load, serialize
from shared_records import check_sources, matrix_for, point, summary
from test_opt_contract import example
from test_results_txt import write_json, write_csv


def shared_fixture():
    s=example(False)
    s['sources']={'verify-fixed':'ppo_matrix/211-whole-101'}
    t=s['trials'][-2]
    assert t['tag']=='verify-fixed'
    r=dict(stage='ppo_matrix',tag='211-whole-101',seed=101,algorithm='ppo',envs=16,
           mode='vla',diagnose=0,transitions=8192,updates=512,layout='211',groups=1,
           pipeline=0,image_transfer='fp32',gpu_order='0123',limit=None,
           seconds=t['seconds'],process_s=t['process_s'])
    common=dict(mode='vla',algorithm='ppo',envs=16,steps=8192,rollout_size=512,epochs=4,
                image_transfer='fp32',gpu_order='0123')
    plans=dict(ppo_matrix=dict(stage='placement',repeats=4,**common),
               ppo_tune=dict(stage='tune',grid='matched',max_groups=2,repeats=3,seed=42,
                             matrix_source='ppo_matrix',selected={'fixed':['211',1,16,None,False]},**common))
    return dict(studies=[s],records=[r],plans=plans,pairs={'ppo_tune':{'fixed':[0]}},
                notes=['partial synthetic data'],details={0:{}},meta={},hardware={},links=[],
                evaluations=[],preflight=[],invalid=[])


class SharedProtocol(unittest.TestCase):
    def test_typed_grid(self):
        self.assertEqual(point(['121',2,16,None,True]),('121',2,1,'fp32','0123',0))
        self.assertTrue(in_matrix(point(['112',2,16,16,False]),'sac'))
        self.assertFalse(in_matrix(point(['112',2,16,32,False]),'sac'))
        self.assertFalse(in_matrix(('211',1,0,'uint8','0123',16),'sac'))

    def test_held_out_no_seed_leakage(self):
        d=shared_fixture()
        st=d['studies'][0]
        for k,v in [('seed',42),('envs',8),('image_transfer','uint8'),('gpu_order','0132'),
                    ('process_s',90),('diagnose',1),('seconds',9)]:
            rows=deepcopy(d['records'])
            rows[0][k]=v
            with self.assertRaises(ValueError):
                check_sources([st],rows,d['plans'],[])
        d['plans']['ppo_tune']['matrix_source']='matrix'
        with self.assertRaises(ValueError):
            matrix_for('ppo_tune',d['plans'])

    def test_shared_matrix_maps_only_selected_spec(self):
        d=shared_fixture()
        with patch('results_txt.collect_pairs',return_value={'ppo_tune':{'fixed':{'101':8192/40}}}):
            self.assertEqual(checked_pairs(None,d['records'],d['plans'],[],[]),d['pairs'])
            self.assertFalse(checked_pairs(None,d['records'],d['plans'],[0],[]))

    def test_portable_ids_and_unique_actors(self):
        with tempfile.TemporaryDirectory() as box:
            root=Path(box)
            p=root/'results.txt'
            p.write_text(serialize(shared_fixture()),encoding='utf-8')
            d=load(p)
            self.assertEqual(d['studies'][0]['sources']['verify-fixed'],'ppo_matrix/211-whole-101')
            physical,refs=summary(d)
            self.assertEqual(len(physical),6)
            self.assertEqual(len(refs),2)
            s=d['studies'][0]
            s['complete']=True
            for stage in ('opt_ppo','ppo_matrix'):
                write_json(root/stage/'protocol.json',dict(checkpoint='frozen'))
            write_json(root/'ppo_tune/comparison.json',{})
            targets=targets_for(root,d,'ppo','frozen')
            self.assertEqual(len(targets),3)  # base plus exactly two distinct actors
            self.assertIn(root/'ppo_matrix/211-whole-101/actor.pt',targets.values())

    def test_only_one_gpu_window(self):
        with tempfile.TemporaryDirectory() as box, tempfile.TemporaryDirectory() as out:
            root=Path(box)
            write_csv(root/'windows.csv',[dict(tag=t,exit_code=0) for t in ('first','second')])
            write_csv(root/'gpu.csv',[dict(power_w=120)])
            measurement_logs(root,'second',Path(out))
            self.assertEqual([r['tag'] for r in _rows(Path(out)/'windows.csv')],['second'])
            self.assertEqual(len(list(_rows(Path(out)/'gpu.csv'))),1)

    def test_matrix_lock_and_extra_arms(self):
        c=object.__new__(Campaign)
        c.args=SimpleNamespace(algorithm='ppo')
        c.data={'selected':{'fixed':'a','cbo':'b','ucb':'b'},'queries':{}}
        c.cfg={'methods':['cbo','ucb']}
        c.previous={'a':dict(x=['211',1,0,'fp32','0123',0]),
                    'b':dict(x=['211',1,0,'uint8','0123',0])}
        self.assertEqual(c.extra_points(101),[tuple(c.previous['b']['x'])])
        self.assertEqual(c.extra_points(104),[])
        with self.assertRaises(ValueError):
            c.prepare_confirmations()


if __name__=='__main__':
    unittest.main()
