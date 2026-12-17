import unittest
import torch
from sac import Replay, SAC
from backend import Toy

class Checks(unittest.TestCase):
    def test_wrap(self):
        r=Replay(5,11)
        for i in [0,3,6]:
            r.add(torch.arange(i,i+3))
        self.assertEqual(sorted(r.buf[0].tolist()),[4,5,6,7,8])
        self.assertEqual(r.total,9)
        self.assertEqual(len(r.sample(32)[0]),32)
        self.assertEqual(r.total,9)

    def test_update(self):
        torch.manual_seed(3)
        model=SAC(6,2,[torch.device('cpu')])
        before=[p.clone() for p in model.actor.parameters()]
        model.update((torch.randn(12,6),torch.rand(12,2),torch.rand(12,1),torch.randn(12,6),
                      torch.zeros(12,1,dtype=torch.bool),torch.ones(12,1,dtype=torch.bool),None))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.actor.parameters())))
        self.assertFalse(any(t.requires_grad for t in model.target.parameters()))

    def test_reset(self):
        env=Toy(4,33)
        original=env.obs()[0]
        after=env.reset(torch.tensor([False,True,True,False]))[0]
        self.assertTrue(torch.equal(original[[0,3]],after[[0,3]]))
        self.assertFalse(torch.equal(original[[1,2]],after[[1,2]]))

if __name__=='__main__':
    unittest.main()
