"""Server-only synthetic tests for isolated evaluation and result reuse."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from unittest import TestCase
from unittest.mock import patch

import parallel_eval as pe
from test_results_txt import CKPT, evaluation, write_json


class ParallelEvaluation(TestCase):
    def setUp(self):
        box = TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root = Path(box.name)/"runs"
        self.actors = {}
        for i in range(4):
            label = f"point-{i}"
            actor = self.root/"opt_ppo"/label/"actor.pt"
            actor.parent.mkdir(parents=True)
            actor.touch()
            self.actors[label] = actor
        self.cards = [f"GPU-11111111-2222-3333-4444-{i:012d}" for i in range(4)]
        write_json(self.root/"hardware"/"topology.json",
                   {"devices": [dict(logical=i, uuid=v) for i, v in enumerate(self.cards)]})
        env = patch.dict(os.environ, {"VLA_GPU_UUIDS": ",".join(self.cards),
                                      "CUDA_VISIBLE_DEVICES": "3,5,6,7"})
        env.start()
        self.addCleanup(env.stop)

    def test_skip_verified_alias_and_duplicate(self):
        actor = self.actors["point-0"]
        evaluation(self.root, "legacy", str(actor))
        with patch.object(pe, "_launch") as launch:
            labels = pe.run_targets(self.root, CKPT, {"one": actor, "two": actor})
            self.assertEqual(labels, {"one": "legacy", "two": "legacy"})
            launch.assert_not_called()

    def test_incompatible_or_incomplete_must_not_be_overwritten(self):
        actor = self.actors["point-0"]
        evaluation(self.root, "previous", str(actor))
        with patch.object(pe, "_launch") as launch:
            with self.assertRaises(ValueError):
                pe.run_targets(self.root, "a-different-ckpt", {"previous": actor})
            with self.assertRaises(ValueError):
                pe.run_targets(self.root, CKPT, {"previous": self.actors["point-1"]})
            (self.root/"test"/"previous"/"summary.json").write_text("{}")
            with self.assertRaises(ValueError):
                pe.run_targets(self.root, CKPT, {"previous": actor})
            launch.assert_not_called()

    def test_workers_cannot_escape_assignment(self):
        with patch.object(pe, "_launch") as launch:
            for count in (0, 1.5, True, 5):
                with self.assertRaises(ValueError):
                    pe.run_targets(self.root, CKPT, self.actors, count)
            with patch.object(pe, "_cuda_uuids", return_value=self.cards[::-1]):
                with self.assertRaises(RuntimeError):
                    pe.run_targets(self.root, CKPT, self.actors, workers=2)
            with patch.dict(os.environ, {"VLA_GPU_UUIDS": ",".join(self.cards[:3])}):
                with self.assertRaises(RuntimeError):
                    pe.run_targets(self.root, CKPT, self.actors, workers=3)
            with patch.dict(os.environ, {"VLA_GPU_UUIDS": self.cards[0],
                                         "CUDA_VISIBLE_DEVICES": self.cards[0]}):
                with patch.object(pe, "_cuda_uuids", return_value=[self.cards[1]]):
                    with self.assertRaises(RuntimeError):
                        pe._worker()
            launch.assert_not_called()

    def test_child_env_is_private_and_single_worker_preserves_visibility(self):
        with patch.object(pe.subprocess, "run") as run:
            pe._launch(self.root/"test"/"base", CKPT, None, None)
            self.assertNotIn("env", run.call_args.kwargs)
            self.assertIn("--base-only", run.call_args.args[0])
            pe._launch(self.root/"test"/"other", CKPT, self.actors["point-0"], self.cards[2])
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["VLA_GPU_UUIDS"], self.cards[2])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], self.cards[2])
            self.assertIn("--eval-actor", run.call_args.args[0])
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,5,6,7")
        self.assertEqual(os.environ["VLA_GPU_UUIDS"], ",".join(self.cards))

    def test_one_per_gpu_checks_results_and_resumes(self):
        # Block each pair of synthetic jobs until the second slot is active.
        gate = Barrier(2, timeout=5)
        active, calls, lock = set(), [], Lock()

        def launch(folder, ckpt, actor, gpu):
            with lock:
                self.assertNotIn(gpu, active)
                active.add(gpu)
                calls.append((folder.name, gpu))
            gate.wait()
            evaluation(self.root, folder.name, str(actor))
            with lock:
                active.remove(gpu)

        targets = dict(self.actors, duplicate=self.actors["point-0"])
        with patch.object(pe, "_cuda_uuids", return_value=self.cards), patch.object(pe, "_launch", launch):
            aliases = pe.run_targets(self.root, CKPT, targets, workers=2)
            self.assertEqual(aliases["duplicate"], "point-0")
            self.assertEqual(aliases, pe.run_targets(self.root, CKPT, targets, workers=2))
        self.assertEqual(len(calls), 4)
        self.assertEqual({gpu for _, gpu in calls}, set(self.cards[:2]))

    def test_hash_mismatch_stops_further_dispatch(self):
        evaluation(self.root)

        def launch(folder, ckpt, actor, gpu):
            self.assertIsNone(gpu)
            evaluation(self.root, folder.name, str(actor), changed=True)

        with patch.object(pe, "_launch", side_effect=launch) as launch_mock:
            with self.assertRaisesRegex(ValueError, "Initial observations"):
                pe.run_targets(self.root, CKPT, dict(self.actors, base=None))
            self.assertEqual(launch_mock.call_count, 1)

    def test_exclusion(self):
        with pe.exclusive(self.root):
            with self.assertRaises(RuntimeError):
                pe.run_targets(self.root, CKPT, {"base": None})
        with pe.exclusive(self.root):
            self.assertTrue(self.root.is_dir())
