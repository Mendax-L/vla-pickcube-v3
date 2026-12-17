"""No GPU, checkpoint, or robot required. Mocks never produce reported evaluation data."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from evaluate_pickcube import episode, evaluate, net, wilson, TEST, VALIDATION


class Stub:
    device = "cpu"

    def __init__(self):
        self.unwrapped = self

    def reset(self, seed):
        self.seed, self.t = seed, 0
        self.obs = {"agent": {"qpos": torch.zeros(1, 9)},
                    "sensor_data": {"base_camera": {"rgb": torch.zeros(1, 128, 128, 3, dtype=torch.uint8)}}}
        return self.obs, {}

    def step(self, action):
        assert action.shape == (1, 8) and action.abs().max() <= 1
        self.t += 1
        success = self.seed % 2 and self.t == 2
        return (self.obs, torch.ones(1), torch.tensor([success]), torch.tensor([self.t == 50]),
                {"success": torch.tensor([success])})


def base(q, image):
    return torch.zeros(1, 8)


class EvalChecks(unittest.TestCase):
    def test_episode(self):
        torch.set_num_threads(1)
        self.assertEqual(len(TEST), 100)
        self.assertEqual(len(VALIDATION), 20)
        self.assertTrue(set(VALIDATION).isdisjoint(TEST))
        win = episode(Stub(), base, net(65, 16), 1)
        self.assertEqual((win["success"], win["steps"]), (1, 2))
        timeout = episode(Stub(), base, None, 2)
        self.assertEqual((timeout["success"], timeout["steps"], timeout["truncated"]), (0, 50, 1))

    def test_summary(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            summary = evaluate(Stub(), base, None, TEST, Path(d))
            self.assertEqual((summary["episodes"], summary["successes"]), (100, 50))
            self.assertAlmostEqual(summary["wilson_95"][0], .40383, places=4)
            self.assertAlmostEqual(wilson(0, 100)[1], .03699, places=4)
            with (Path(d)/"episodes.csv").open() as f:
                self.assertEqual([int(x["seed"]) for x in csv.DictReader(f)], list(TEST))


if __name__ == "__main__":
    unittest.main()
