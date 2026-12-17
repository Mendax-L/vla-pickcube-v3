"""Independent checks on accounting and the reported findings."""
import csv
from pathlib import Path
from statistics import mean
import unittest
from virtual_study import finish,GRID,SCENARIOS,N,W
from sensitivity import compare

def read(filename):
    with Path('checks/virtual',filename).open() as f:
        return list(csv.DictReader(f))


class VirtualTest(unittest.TestCase):
    def test_reference(self):
        # Verify that the producer determines time with zero-cost learning.
        x=('211',2,16,8)
        self.assertEqual(finish(x,(0.,0.,0.,0.)),N//16*(2*1.36+.9))
        # With zero GPU update work its share of the second card cannot help.
        self.assertLess(compare(1.)['saving_pct'],0.)
        self.assertGreater(compare(0.)['saving_pct'],0.)

    def test_grid(self):
        self.assertEqual(len(set(GRID)),81)
        rows=read('grid.csv')
        self.assertEqual(len(rows),324)
        for row in rows:
            x=(row['layout'],int(row['groups']),int(row['envs']),int(row['limit']))
            self.assertEqual(float(row['time_units']),finish(x,SCENARIOS[row['scenario']]))
        self.assertEqual((N-W)//4,1792)

    def test_tables(self):
        self.assertEqual(round(compare(.2/5.6)['saving_pct'],2),15.91)
        self.assertEqual(round(compare(4.7/5.6)['saving_pct'],2),.98)
        for prefix,gaps in zip(('','random_start/','noise5/','noise10/'),
                         ((8.59,7.16,9.23,.13),(7.95,6.81,8.39,.38),
                          (9.66,9.04,9.98,5.18),(12.55,13.92,13.62,10.01))):
            rows=read(prefix+'search.csv')
            self.assertEqual(len(rows),1600)
            for method,expected in zip(['random','greedy','sa','ucb'],gaps):
                observed=mean(float(r['gap_pct']) for r in rows if r['method']==method)
                self.assertEqual(round(observed,2),expected)
