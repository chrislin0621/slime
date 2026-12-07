import asyncio
import itertools
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
from examples.robodojo import episode_broker
from examples.robodojo import rollout_validity
from examples.robodojo.episode_boundary import finalize
from examples.robodojo.episode_health import atomic_json, infrastructure_reason
from examples.robodojo.policy_tools import PendingShellTimeout, PolicyTools
from slime.rollout.filter_hub.base_types import call_dynamic_filter, should_drop_dynamic_filter_output
from slime.utils.types import Sample


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.episode = Path(temporary.name)
        self.tools = PolicyTools(self.episode, self.episode, None)
        self.addCleanup(self.tools.close)

    def child(self, session, script, age=0):
        process = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.tools.jobs[session] = (process, time.monotonic() - age)
        return process

    def test_e100021_archived_boundary_with_unpolled_exited_jobs(self):
        for session in (50, 82, 101):
            self.child(session, 'print("done")', 2000).wait(timeout=5)
        evidence = {"valid": True, "native_ended": False, "native_success": True, "public_success": False, "reason": "agent_finished"}
        finish = Mock(return_value=evidence)
        result = finalize(self.episode, self.tools, "context_limit", 214, finish)
        self.assertEqual(result, ("context_limit", evidence))
        finish.assert_called_once_with(self.episode)
        settled = json.loads((self.episode / "boundary-settlement.json").read_bytes())
        self.assertEqual((settled["pending_before"], settled["pending_after"]), ([50, 82, 101], []))

    def test_final_action_may_finish_during_drain_without_new_decision(self):
        for reason in ("context_limit", "policy_turn_limit", "no_tool"):
            with self.subTest(reason=reason):
                marker = self.episode / "terminal.json"
                marker.unlink(missing_ok=True)
                process = self.child(1, f'import sys,pathlib;sys.stdin.read();sys.stdout.buffer.write(b"a"*600000);pathlib.Path({str(marker)!r}).touch()')
                result = finalize(self.episode, self.tools, reason, 7, lambda ep: {"reason": "native_terminal", "public_success": True})
                self.assertEqual(result[0], "native_or_finished")
                process.wait(timeout=5)
                self.tools.close()
                self.tools.jobs.clear()

    def test_timeout_quarantined_before_cleanup_never_scored(self):
        self.child(1, "import time;time.sleep(30)")
        drain = self.tools.settle_at_boundary
        finish = Mock()
        with patch.object(self.tools, "settle_at_boundary", lambda terminal: drain(terminal, max_wait=0.05)), self.assertRaises(PendingShellTimeout):
            finalize(self.episode, self.tools, "context_limit", 214, finish)
        finish.assert_not_called()
        atomic_json(self.episode / "host-final.json", {"reason": "agent_finished"})
        self.assertEqual(infrastructure_reason(self.episode), "pending_shell_timeout")
        (self.episode / "sample.json").touch()
        self.assertIsNone(infrastructure_reason(self.episode))


class IsolationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "receipts").mkdir()
        for module in (episode_broker, rollout_validity):
            change = patch.object(module, "run_dir", return_value=self.root)
            change.start()
            self.addCleanup(change.stop)
        self.args = SimpleNamespace(n_samples_per_prompt=8, partial_rollout=False, group_rm=False, dynamic_sampling_filter_path=rollout_validity.FILTER, data_source_path=rollout_validity.SOURCE, reward_key=None)
        self.request = dict(layout="layout", endpoint="url", request_id="a" * 32, seed=272)
        self.broker = episode_broker.Broker.__new__(episode_broker.Broker)
        self.broker.endpoints = {"url"}
        self.broker.rows = {"layout": {}}
        self.broker.guard = threading.Lock()
        self.broker.slots = queue.Queue()
        self.broker.slots.put(4)
        self.broker.full = True
        self.broker.serial = itertools.count(100000)
        self.calls = []

    def invoke(self, outcomes):
        def run(command, **kwargs):
            name = command[5]
            ep = self.root / name
            ep.mkdir()
            self.calls.append((command[6], command[7], kwargs["env"]["RL_PARALLEL_SLOT"]))
            outcome = next(outcomes)
            if outcome == "valid":
                atomic_json(ep / "sample.json", {"reward": 0})
                return SimpleNamespace(returncode=0)
            if outcome == "timeout":
                atomic_json(ep / "boundary-settlement.json", dict(status="pending_shell_timeout", boundary="context_limit", turns=214, pending_after=[50]))
                atomic_json(ep / "host-final.json", {"reason": "agent_finished"})
            return SimpleNamespace(returncode=1)

        with patch.object(episode_broker.subprocess, "run", run):
            return self.broker.sample(self.request)

    def group(self, number):
        return [Sample(group_index=number, index=8 * number + index, status=Sample.Status.TRUNCATED, reward=0.0, weight_versions=["1"], metadata={"rd_receipt": f"valid{index}", "rd_layout_sha256": "layout"}) for index in range(8)]

    def test_single_failure_retries_only_same_slot_layout_seed(self):
        result = self.invoke(iter(("timeout", "valid")))
        self.assertEqual(result["episode"], "e100001")
        self.assertEqual(self.calls[0], self.calls[1])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.broker.slots.get_nowait(), 4)

    def test_two_failures_rejected_even_when_batch_needs_group_then_replaced(self):
        result = self.invoke(iter(("timeout", "timeout")))
        self.assertEqual(len(self.calls), 2)
        group = self.group(1)
        sample = Sample(group_index=1, index=group[0].index, metadata={"rd_layout_sha256": "layout"})
        group[0] = rollout_validity.excluded_sample(self.args, sample, result, self.request, self.root)
        different = self.group(2)
        replacement = self.group(3)
        kept = []
        for candidate in (different, group, replacement):
            verdict = call_dynamic_filter(rollout_validity.keep_verified_group, self.args, candidate)
            if not should_drop_dynamic_filter_output(verdict, remaining_batch_size=2, target_data_size=2):
                kept.append(candidate)
        self.assertEqual([row[0].group_index for row in kept], [2, 3])
        self.assertIsNone(sample.reward)
        self.assertFalse(sample.tokens)
        self.assertTrue((self.root / "receipts" / self.request["request_id"] / "group-exclusion.json").exists())
        self.assertEqual(self.args._rd_rejected_groups, 0)

    def test_refill_only_missing_layout_and_does_not_advance_epoch_cursor(self):
        from examples.robodojo.refill_source import SameLayoutSource

        source = SameLayoutSource.__new__(SameLayoutSource)
        source.args = self.args
        source.sample_group_index = 3
        source.sample_index = 24
        source.sample_offset = 2
        root_prompt = Sample(prompt="input only", metadata={"rd_layout_sha256": "layout"})
        source.dataset = SimpleNamespace(samples=[root_prompt])
        self.args._rd_refill_layouts = ["layout"]
        groups = source.get_samples(2)
        self.assertEqual(len(groups), 1)
        self.assertEqual([item.index for item in groups[0]], list(range(24, 32)))
        self.assertTrue(all(item.group_index == 3 and item.prompt == "input only" and not item.tokens and item.reward is None for item in groups[0]))
        self.assertEqual(source.sample_offset, 2)
        self.assertEqual(self.args._rd_refill_layouts, [])

    def test_native_rollout_loop_finishes_batch_after_exclusion(self):
        from examples.robodojo.refill_source import SameLayoutSource
        from slime.rollout import sglang_rollout as native

        args = self.args
        args.rollout_batch_size = args.over_sampling_batch_size = 2
        args.rollout_all_samples_process_path = args.rollout_sample_filter_path = None
        args.rollout_data_transport = "object-store"
        source = SameLayoutSource.__new__(SameLayoutSource)
        source.args = args
        source.buffer = []
        source.sample_index = source.sample_group_index = source.sample_offset = 0

        class Dataset:
            samples = [Sample(prompt="first", metadata={"rd_layout_sha256": "layout"}), Sample(prompt="second", metadata={"rd_layout_sha256": "another"})]

            def __len__(self):
                return len(self.samples)

        source.dataset = Dataset()
        result = self.invoke(iter(("timeout", "timeout")))
        state = SimpleNamespace(remaining_batch_size=0, pendings=set(), reset=Mock())
        batches = []

        async def finish_group(members):
            for item in members:
                if item.index == 0:
                    rollout_validity.excluded_sample(args, item, result, self.request, self.root)
                else:
                    item.status = Sample.Status.COMPLETED
                    item.reward = 0.0
                    item.weight_versions = ["1"]
                    item.metadata["rd_receipt"] = str(item.index)
            return members

        def submit(groups):
            batches.append([members[0].group_index for members in groups])
            state.remaining_batch_size += len(groups)
            for members in groups:
                state.pendings.add(asyncio.create_task(finish_group(members)))

        state.submit_generate_tasks = submit

        async def no_pending(*unused):
            self.assertFalse(state.pendings)
            return []

        with patch.object(native, "GenerateState", return_value=state), patch.object(native, "abort", no_pending):
            output, partial = asyncio.run(native.generate_rollout_async(args, 0, source.get_samples))
        self.assertFalse(partial)
        self.assertEqual(batches, [[0, 1], [2]])
        self.assertEqual(source.sample_offset, 2)
        self.assertEqual([members[0].prompt for members in output.samples], ["second", "first"])
        self.assertEqual(len({item.index for members in output.samples for item in members}), 16)
        self.assertEqual(output.metrics["rollout/dynamic_filter/drop_robodojo_unverified_infrastructure"], 1)

    def test_unknown_faults_and_unverified_exclusion_stay_fatal(self):
        with self.assertRaisesRegex(RuntimeError, "did not produce verified"):
            self.invoke(iter(("unknown",)))
        self.assertEqual(len(self.calls), 1)
        group = self.group(1)
        group[-1].weight_versions = ["2"]
        with self.assertRaisesRegex(ValueError, "mixed policy"):
            rollout_validity.keep_verified_group(self.args, group)


if __name__ == "__main__":
    unittest.main()
