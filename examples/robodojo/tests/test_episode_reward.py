import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from examples.robodojo.online_protocol import SCHEMA, boundary, digest, for_episode, score, validate
from examples.robodojo.policy_tools import PolicyTools

from examples.robodojo.episode_reward import EFFICIENCY_BUDGET, HostOutcome, score_episode, validate_policy_turn


class RewardTests(unittest.TestCase):
    def test_frozen_cap_and_calibrated_bonus(self):
        config = validate({"schema": SCHEMA, "max_policy_turns": 4, "alpha": 0.04, "task_efficiency_budget": {"deposit_coin": 4}, "manifest_sha256": "a" * 64, "results_sha256": "b" * 64})
        self.assertIsNone(boundary(None, 3, config))
        self.assertEqual(boundary(None, 4, config), "policy_turn_limit")
        self.assertEqual(boundary("native_or_finished", 4, config), "native_or_finished")
        with self.assertRaises(RuntimeError):
            boundary(None, 5, config)
        for task, turns, success, expected in [("deposit_coin", 2, True, 1.02), ("deposit_coin", 4, True, 1.0), ("deposit_coin", 4, False, 0.0), ("build_tower", 2, True, 1.0)]:
            self.assertAlmostEqual(score(HostOutcome(task, True, success, success, success, turns), config), expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "step372-calibration"
            folder.mkdir()
            (folder / "HOLD.json").touch()
            self.assertIsNone(for_episode(root, "e600004"))
            with self.assertRaises(RuntimeError):
                for_episode(root, "e010008")
            (folder / "HOLD.json").unlink()
            with self.assertRaises(FileNotFoundError):
                for_episode(root, "e010008")
            (folder / "training-protocol.json").write_text(json.dumps(config))
            self.assertEqual(digest(for_episode(root, "e010008")), digest(config))

    def test_last_async_shell_can_finish_without_another_model_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "settled"
            tools = PolicyTools(root, root, None)
            process = subprocess.Popen([sys.executable, "-c", 'import pathlib,sys;sys.stdin.read();sys.stdout.buffer.write(b"x"*150000);pathlib.Path(sys.argv[1]).touch()', str(marker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            tools.jobs[1] = (process, time.monotonic())
            try:
                tools.settle_at_boundary(lambda: False)
                self.assertTrue(marker.is_file())
                self.assertEqual(process.returncode, 0)
                self.assertFalse(tools.jobs)
            finally:
                tools.close()

    def test_success_timing_and_saturation(self):
        for task, budget in EFFICIENCY_BUDGET.items():
            for turns, expected in ((budget // 2, 1.025), (budget, 1.0), (budget * 2, 1.0)):
                outcome = HostOutcome(task, True, True, True, True, turns)
                self.assertAlmostEqual(score_episode(outcome), expected)
                self.assertEqual(score_episode(outcome, efficiency=False), 1.0)

    def test_failure_does_not_reward_early_exit(self):
        for ended, success in ((True, False), (False, True), (False, False)):
            self.assertEqual(score_episode(HostOutcome("deposit_coin", True, ended, success, False, 1)), 0.0)

    def test_do_not_score_invalid_evidence(self):
        for valid, public, turns in ((False, False, 1), (True, False, 1), (True, True, 0)):
            with self.assertRaises(ValueError):
                score_episode(HostOutcome("deposit_coin", valid, True, True, public, turns))

    def test_invalid_generation_not_counted(self):
        validate_policy_turn([1, 2], [-0.1, -1])
        for tokens, values in (([], []), ([1], []), ([1], [float("nan")]), ([1], [0.4])):
            with self.assertRaises(ValueError):
                validate_policy_turn(tokens, values)
