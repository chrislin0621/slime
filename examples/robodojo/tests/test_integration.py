import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.robodojo.episode_reward import HostOutcome
from examples.robodojo.online_protocol import boundary, digest, score
from examples.robodojo.paths import HERE, REPO, run_dir
from examples.robodojo.prepare import check_inputs, file_hash, prompts
from examples.robodojo.start import allocation
from slime.utils.misc import load_function


class IntegrationTests(unittest.TestCase):
    def test_dotted_hooks_resolve_from_checkout(self):
        for hook in ["slime_robodojo.generate", "rollout_validity.keep_verified_group", "refill_source.SameLayoutSource", "train_audit.before_train_step"]:
            self.assertTrue(callable(load_function("examples.robodojo." + hook)))

    def test_production_reward_and_cap(self):
        protocol, _ = check_inputs()
        for task in protocol["task_efficiency_budget"]:
            for turns, expected in [(60, 1.025), (120, 1.0), (500, 1.0)]:
                self.assertAlmostEqual(score(HostOutcome(task, True, True, True, True, turns), protocol), expected)
                self.assertEqual(score(HostOutcome(task, True, False, False, False, turns), protocol), 0.0)
        self.assertIsNone(boundary(None, 499, protocol))
        self.assertEqual(boundary(None, 500, protocol), "policy_turn_limit")
        self.assertEqual(boundary("native_or_finished", 500, protocol), "native_or_finished")

    def test_only_training_layouts_in_balanced_prompts(self):
        _, splits = check_inputs()
        rows = list(prompts(splits["train"], []))
        self.assertEqual(len(rows), 570)
        self.assertEqual({row["metadata"]["rd_layout_sha256"] for row in rows}, {row["layout_sha256"] for row in splits["train"]})

    def test_no_output_in_repo(self):
        for path in [str(REPO), str(HERE / "run"), "relative"]:
            with patch.dict(os.environ, RD_RUN=path), self.assertRaises(ValueError):
                run_dir()

    def test_busy_gpus_never_claimed(self):
        protocol, _ = check_inputs()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dirname in ["image/root/Megatron-LM/megatron/core", "native/tasks", "native/config", "native-train", "step372-calibration"]:
                (root / dirname).mkdir(parents=True)
            for name in ["image/root/Megatron-LM/megatron/core/__init__.py", "native-train/train.jsonl", "first-turn.json"]:
                (root / name).touch()
            (root / "step372-calibration/training-protocol.json").write_text(json.dumps(protocol))
            (root / "prepared.json").write_text(json.dumps({"model": "fixture", "train_sha256": file_hash(root / "native-train/train.jsonl"), "prefix_file_sha256": file_hash(root / "first-turn.json"), "protocol_sha256": digest(protocol)}))
            with patch.dict(os.environ, RD_MODEL="fixture", RD_IMAGE_ROOT=str(root / "image"), RD_NATIVE_TASKS=str(root / "native"), RD_COLLECT_PYTHON="/bin/sh"), patch("examples.robodojo.start.subprocess.check_output", return_value="1234\n"), self.assertRaisesRegex(RuntimeError, "GPUs occupied"):
                allocation(root)
            self.assertFalse((root / "native-train/eight-card/allocation.json").exists())
