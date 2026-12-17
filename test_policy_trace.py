"""Server checks for RL accounting and deterministic SVG construction."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

from schedule_plot import clean, draw, read, cycle_window
from study import matched_space, check_rounds
from trace_adapter import from_run


class PolicyTrace(TestCase):
    def test_matched(self):
        points=matched_space(['211','121','112'],2)
        self.assertEqual(len(set(points)),9)
        self.assertNotIn(('211',1,2),points)
        self.assertIn(('121',2,1),points)
        rows=[dict(behavior_version=i,published_version=i+1,transitions=512,
                   total_transitions=512*(i+1),updates=32,total_updates=32*(i+1)) for i in range(16)]
        self.assertEqual(check_rounds(rows,8192,512,4,64),512)
        rows[3]['behavior_version']=2
        with self.assertRaises(ValueError):
            check_rounds(rows,8192,512,4,64)

    def test_frozen_drawing(self):
        directory=Path(__file__).with_name('examples')/'schedule'
        for prefix in ('','ppo_'):
            events=read(directory/(prefix+'events.csv'))
            flows=read(directory/(prefix+'flows.csv'))
            svg=draw(events,flows)
            self.assertEqual(svg,draw(events[::-1],flows[::-1]))
            ElementTree.fromstring(svg)
            self.assertIn('marker-end=',svg)
            self.assertNotIn('marker-end=',draw(events,flows,flow_mode='none'))
            with self.assertRaises(ValueError):
                clean(events+[events[0]],flows)
            with self.assertRaises(ValueError):
                clean(events,[dict(source='missing',target=events[0]['id'])])
            with self.assertRaises(ValueError):
                clean(events,[dict(source=events[-1]['id'],target=events[0]['id'])])

    def test_host_and_diagnostic_are_distinct(self):
        with TemporaryDirectory() as temp:
            trial=Path(temp)
            (trial/'timeline.csv').write_text(
                'cycle,group,stage,start_s,end_s,batch,version,done_count\n'
                '0,0,step,0.001,0.003,8,0,0\n0,0,infer,0.004,0.007,8,0,0\n')
            events,edges=from_run(trial)
            self.assertEqual({e['device'] for e in events},{'Host'})
            self.assertEqual(cycle_window(events,0,0),(1,7))
            self.assertTrue(edges)
            (trial/'costs.csv').write_text(
                'phase,pid,device,start_s,end_s,elapsed_ms,payload_bytes,items,cycle,group\n'
                'sim_physics_render,8,cuda:0,0.001,0.002,1,0,8,0,0\n'
                'sim_observation_d2h,8,cuda:0,0.002,0.003,1,393216,8,0,0\n')
            events,edges=from_run(trial)
            self.assertEqual({e['device'] for e in events},{'GPU 0'})
            self.assertEqual(edges[0]['bytes'],393216)
            ElementTree.fromstring(draw(events,edges))
