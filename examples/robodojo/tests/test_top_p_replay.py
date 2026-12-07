import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from sglang.srt.managers.tokenizer_manager import _encode_top_p_token_ids
from slime.data.batch_builder import BatchBuilder
from slime.utils.types import Sample
from examples.robodojo.slime_robodojo import pack
from examples.robodojo.top_p_replay import FILENAME, Replay, load, request_support


ROOT = Path(__file__).resolve().parent


def metadata(rows, scores):
    ids, offsets = _encode_top_p_token_ids(rows)
    return dict(top_p_token_ids=ids, top_p_token_offsets=offsets, top_p_log_probs=base64.b64encode(np.asarray(scores, dtype="<f4").tobytes()).decode())


class TopPTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.episode = Path(temp.name)
        self.args = SimpleNamespace(
            rollout_top_p=0.95, hf_checkpoint="test-only", reward_key=None, use_score_centering=False, advantage_estimator="grpo", rewards_normalization=True, grpo_std_normalization=True, n_samples_per_prompt=1, rollout_batch_size=1, custom_reward_post_process_path=None, custom_convert_samples_to_train_data_path=None
        )

    def test_native_sampler_wire_two_turns_to_slime_batch(self):
        params = dict(top_p=0.95, temperature=0.8, custom_params={"keep": True})
        request_support(params)
        self.assertEqual(params, dict(top_p=0.95, temperature=0.8, custom_params=dict(keep=True, return_top_p_token_ids=True, return_top_p_log_probs=True)))
        tokens = [10, 20, 97, 98, 99, 30]
        mask = [1, 1, 0, 0, 0, 1]
        logp = [-0.25, 0.0, 0.0, 0.0, 0.0, -0.5]
        replay = Replay()
        replay.policy(metadata([[11, 10], [20]], [-1.5, -0.25, 0]), tokens[:2], logp[:2])
        replay.observation(3)
        replay.policy(metadata([[30, 31]], [-0.5, -1.0]), tokens[-1:], logp[-1:])
        record = replay.save(self.episode, tokens, mask)
        layout = {"task": "deposit_coin", "layout_sha256": "layout"}
        evidence = {"valid": True, "native_ended": False, "native_success": True, "public_success": False, "reason": "agent_finished"}
        for name, obj in [("layout", layout), ("host-final", evidence), ("sample", dict(tokens=[1, *tokens], prompt_length=1, loss_mask=mask, rollout_log_probs=logp, top_p_replay=record, frames=[], turns=2, reward=0.0, boundary="no_tool", host=evidence, layout_sha256=layout["layout_sha256"]))]:
            (self.episode / (name + ".json")).write_text(json.dumps(obj))
        processor = Mock()
        processor.tokenizer.convert_tokens_to_ids.return_value = 900
        with patch("examples.robodojo.slime_robodojo.run_dir", return_value=self.episode.parent), patch("examples.robodojo.slime_robodojo.processor_for", return_value=processor), patch("examples.robodojo.slime_robodojo.for_episode", return_value=None):
            packed = pack(self.args, Sample(group_index=0, index=0, metadata={"rd_layout_sha256": layout["layout_sha256"]}), self.episode, "test-only")
        batch = BatchBuilder(self.args).convert([packed])
        self.assertEqual(batch["rollout_top_p_token_ids"][0].tolist(), [11, 10, 20, 30, 31])
        self.assertEqual(batch["rollout_top_p_token_offsets"][0].tolist(), [0, 2, 3, 3, 3, 3, 5])
        self.assertEqual(batch["loss_masks"], [mask])
        self.assertEqual(batch["rollout_log_probs"], [logp])

    def test_missing_previous_batch_not_usable(self):
        with self.assertRaisesRegex(ValueError, "No attested"):
            load(self.episode, None, 0.95, [10], [1])

    def test_bad_sampler_evidence_rejected(self):
        for meta in ({}, metadata([[]], []), metadata([[11]], [-0.5]), metadata([[10]], [-0.6]), metadata([[10, 10]], [-0.5, -0.5])):
            with self.subTest(meta=meta), self.assertRaises(ValueError):
                Replay().policy(meta, [10], [-0.5])

    def test_changed_mask_policy_or_file_rejected(self):
        replay = Replay()
        replay.policy(metadata([[10]], [0]), [10], [0])
        replay.observation(1)
        row = replay.save(self.episode, [10, 99], [1, 0])
        for top_p, mask in [(0.99, [1, 0]), (0.95, [0, 1])]:
            with self.assertRaises(ValueError):
                load(self.episode, row, top_p, [10, 99], mask)
        with (self.episode / FILENAME).open("ab") as output:
            output.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            load(self.episode, row, 0.95, [10, 99], [1, 0])
