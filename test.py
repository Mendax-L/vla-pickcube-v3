import unittest,csv
from scheduler import Budget, predict, anneal

class Test(unittest.TestCase):
    def test_limits(self):
        x=Budget()
        x.insert(1024)
        self.assertEqual(x.pending,0)
        x.insert(120)
        self.assertEqual(x.pending,30)
        self.assertEqual(x.permit(False,0,2),0)
        self.assertEqual(x.permit(True,3,2),0)
        self.assertEqual(x.permit(True,2,2),8)
        for _ in range(4):
            x.complete(x.permit(True,0,2))
        self.assertEqual(x.pending,0)
        with self.assertRaises(ValueError):
            x.complete()
        x.insert(43)
        self.assertTrue(x.pause_producer(10))
    def test_rates(self):
        with open('example.csv') as f:
            rows=list(csv.DictReader(f))
        scores=[predict(r,.25,64)[0] for r in rows]
        self.assertEqual(scores,[80,80,120])
        self.assertEqual(anneal(scores),2)
        self.assertEqual(predict(dict(rows[2],sample_s=640),.25,64),(40,'replay'))
        self.assertEqual(predict(dict(rows[2],insert_s=10),.25,64),(10,'write'))
if __name__=='__main__':
    unittest.main()
