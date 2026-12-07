import json
import tempfile
import unittest
from pathlib import Path

from examples.robodojo.episode_health import retryable_infrastructure
from examples.robodojo.reset_capacity import admit


class ResetCapacityTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.episode = Path(temporary.name)
        self.elapsed = 0

    def sleep(self, seconds):
        self.elapsed += seconds

    def run_gate(self, measure):
        return admit(self.episode, 4, measure, 120, lambda: self.elapsed, self.sleep)

    def record(self):
        return json.loads((self.episode / "gpu-admission.json").read_bytes())

    def test_transient_low_headroom_is_not_an_episode_failure(self):
        readings = iter((29000, 32768, 32769))
        self.run_gate(lambda: next(readings))
        self.assertEqual((self.record()["status"], self.elapsed), ("admitted", 10))
        self.assertFalse(retryable_infrastructure(self.episode))

    def test_persistent_low_headroom_allows_only_pre_policy_retry(self):
        with self.assertRaises(TimeoutError):
            self.run_gate(lambda: 32768)
        self.assertEqual((self.record()["status"], self.elapsed), ("expired", 120))
        self.assertTrue(retryable_infrastructure(self.episode))
        for proof in ("ready.json", "serving-route.json", "turns.jsonl", "terminal.json", "host-final.json", "sample.json"):
            path = self.episode / proof
            path.touch()
            self.assertFalse(retryable_infrastructure(self.episode), proof)
            path.unlink()

    def test_device_query_or_ownership_failure_is_fatal(self):
        def unrelated():
            raise RuntimeError("GPU has unrelated process")

        with self.assertRaises(RuntimeError):
            self.run_gate(unrelated)
        self.assertEqual(self.elapsed, 0)
        self.assertFalse(retryable_infrastructure(self.episode))
