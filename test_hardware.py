"""Server-side, hardware-free contract checks. All records live in a temporary directory."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from dashboard_data import collect
from build_dashboard import render, collect_pairs
from preflight import assess


def stamp(i):
    return f'2026-01-01T00:00:{i:02d}+00:00'


def table(path, header, rows):
    with path.open('w', newline='') as f:
        output=csv.writer(f)
        output.writerow(header.split())
        output.writerows(rows)


class HardwareContract(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.stage=self.root/'diagnostic'
        self.trial=self.stage/'trial'
        self.trial.mkdir(parents=True)
        self.ids=['GPU-'+str(i) for i in range(4)]
        table(self.stage/'measurements.csv','tag seed app_start_utc app_end_utc diagnose',
              [('trial',101,stamp(2),stamp(3),True)])
        table(self.stage/'windows.csv','start_utc end_utc',[(stamp(0),stamp(5))])
        table(self.stage/'gpu.csv','timestamp_utc gpu_uuid memory_used_mib memory_total_mib utilization_pct power_w',
              [(stamp(t),u,900 if t==1 else 300,1000,30,90) for t in range(6) for u in self.ids])
        (self.trial/'summary.json').write_text(json.dumps(dict(app_start_utc=stamp(2),
              app_end_utc=stamp(3),updates=96)))
        table(self.trial/'costs.csv','phase device elapsed_ms items payload_bytes',
              [('vla_forward','cuda:1',5,4,0),('vla_forward','cuda:1',15,4,0)])
        table(self.trial/'host_threads.csv',
              'timestamp_utc pid tid start_ticks cpu_core_pct voluntary_switches_total involuntary_switches_total',
              [(stamp(2),3,4,100,90,9,0),(stamp(3),3,4,100,80,18,2)])

    def test_scope_and_service(self):
        trial=collect(self.root)['runs'][0]
        self.assertEqual([g['used_mib'] for g in trial['gpus']],[300]*4)
        self.assertEqual(trial['series'][-1]['vol_s'],9)
        self.assertEqual(trial['series'][-1]['invol_s'],2)
        event=trial['costs'][0]
        self.assertEqual((event['p50'],event['p95'],event['devices'][0]['items_s']),(10,15,400))
        self.assertEqual(assess(self.stage,self.ids,101,0)['status'],'below_reserve_review')
        self.assertEqual(assess(self.stage,self.ids,100,0)['status'],'sampled_within_limit')
        self.assertEqual(assess(self.stage,self.ids,100,1)['status'],'failed_review_log')
        self.assertEqual(assess(self.stage,self.ids[:-1]+['GPU-other'],10,0)['status'],'incomplete_review')

    def test_dashboard_embedding(self):
        self.assertIn('"phase":"vla_forward"',render(self.root))
        (self.stage/'rates-101.json').write_text('{"mock":5}')
        (self.stage/'protocol.json').write_text('{"mode":"vla","steps":8192,"warmup":1024,"diagnose":true}')
        self.assertEqual(collect_pairs(self.root),{})
        self.stage.rename(self.root/'io')
        self.assertEqual(collect_pairs(self.root),{})
        (self.root/'io'/'protocol.json').write_text('{"mode":"vla","steps":8192,"warmup":1024}')
        self.assertEqual(collect_pairs(self.root),{'io':{'mock':{'101':5}}})
