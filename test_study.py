from unittest import TestCase
from optimize import select,space
from profile_plan import critical,replay
from study import paired


class Lesson(TestCase):
    def test_dependency(self):
        self.assertEqual(critical([4,4],[6,6],False),20)
        self.assertEqual(critical([4,4],[6,6],True),16)
        self.assertEqual(critical([6,6],[4,4],True),16)
        self.assertEqual(critical([4],[6],True),10)

    def test_queue(self):
        events=[]
        for i in range(5):
            for stage,group,dt in [('step',0,1),('infer',0,1),('learn',-1,10 if not i else 0)]:
                events.append(dict(cycle=i,group=group,stage=stage,start_s=0,end_s=dt))
        # First batch received at 2, second popped at 12, fourth enqueue blocked
        # from 8 to 12. The last batch then costs two more units of production.
        self.assertEqual(replay(events,1,True),14)

    def test_budget(self):
        grid=space(['211','121','112'])
        self.assertEqual(len(grid),81)
        for method in ['sa','greedy','random','ucb']:
            visits=[]
            def score(x):
                visits.append(x)
                return 1.+x[2]/10
            seen=select(method,grid,grid[0],8,score)
            self.assertEqual(len(visits),8)
            self.assertEqual(list(seen),visits)
            self.assertEqual(seen,select(method,grid,grid[0],8,score))

    def test_relative(self):
        self.assertAlmostEqual(paired({'a':[1,2],'b':[2,3]},'a')['b']['mean_gain_pct'],75.)
