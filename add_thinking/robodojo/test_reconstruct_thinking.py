import copy
import unittest

import reconstruct_thinking as rt


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        self.source = {"id": "example", "task_name": "task", "source": "original",
                       "images": [], "conversations": [
                           {"from": "system", "value": "Rules"},
                           {"from": "human", "value": "Observation"},
                           {"from": "gpt", "value": "<think>\n\n</think>\n\n<tool_call>test</tool_call>"},
                           {"from": "human", "value": "Result"},
                           {"from": "gpt", "value": "<think>\n\n</think>\n\nDone"}]}
        self.annotations = {"thinking": [
            {"conversation_index": 2, "evidence_indices": [1],
             "thinking": "I should inspect the supplied observation before deciding the next movement."},
            {"conversation_index": 4, "evidence_indices": [3],
             "thinking": "The recorded result supports reporting completion of this short test."}]}

    def test_full_request_includes_all_messages(self):
        body, targets, hashes = rt.prepare_request(self.source, rt.DEFAULT_MODEL, "xhigh", 65536)
        self.assertEqual(targets, [2, 4])
        self.assertEqual(hashes, [])
        self.assertEqual(body["model"], "gt-6.1-sol-a")
        text = "".join(b.get("text", "") for b in body["input"][0]["content"])
        for i, message in enumerate(self.source["conversations"]):
            self.assertIn(f"BEGIN TRANSCRIPT MESSAGE {i};", text)
            self.assertIn(message["value"], text)
        self.assertNotIn("tools", body)

    def test_only_thinking_changes(self):
        original = copy.deepcopy(self.source)
        entries = rt.validate_annotations(self.annotations, [2, 4])
        result = rt.insert_annotations(self.source, entries)
        self.assertEqual(self.source, original)
        self.assertEqual(result["source"], "original")
        self.assertEqual(result["images"], [])
        for index in (0, 1, 3):
            self.assertEqual(result["conversations"][index], original["conversations"][index])
        for index in (2, 4):
            self.assertEqual(rt.THINK_BLOCK.sub("", result["conversations"][index]["value"]),
                             rt.THINK_BLOCK.sub("", original["conversations"][index]["value"]))

    def test_future_evidence_rejected(self):
        self.annotations["thinking"][0]["evidence_indices"] = [3]
        with self.assertRaisesRegex(ValueError, "future"):
            rt.validate_annotations(self.annotations, [2, 4])

    def test_missing_target_rejected(self):
        self.annotations["thinking"].pop()
        with self.assertRaisesRegex(ValueError, "omitted"):
            rt.validate_annotations(self.annotations, [2, 4])

    def test_existing_thinking_rejected(self):
        self.source["conversations"][2]["value"] = "<think>Already annotated</think>Action"
        with self.assertRaisesRegex(ValueError, "empty"):
            rt.prepare_request(self.source, rt.DEFAULT_MODEL, "xhigh", 65536)

    def test_generated_training_if_present(self):
        path = rt.ROOT / "robodojo_train_1_with_thinking.txt"
        if not path.is_file():
            self.skipTest("Live model generation has not completed")
        original = rt.load_json(rt.ROOT / "robodojo_train_1.txt")
        generated = rt.load_json(path)
        manifest = rt.load_json(path.with_suffix(".manifest.json"))
        self.assertEqual(set(generated), set(original))
        self.assertEqual(manifest["model"], "gt-6.1-sol-a")
        self.assertFalse(manifest["original_thinking_recovered"])
        self.assertEqual(manifest["all_messages_submitted"], 212)
        self.assertEqual(manifest["all_images_submitted"], 41)
        for key in original:
            if key != "conversations":
                self.assertEqual(generated[key], original[key])
        self.assertEqual(len(generated["conversations"]), len(original["conversations"]))
        annotated = 0
        for before, after in zip(original["conversations"], generated["conversations"]):
            self.assertEqual(before["from"], after["from"])
            if before["from"] != "gpt":
                self.assertEqual(before, after)
            else:
                annotated += 1
                block = rt.THINK_BLOCK.match(after["value"])
                self.assertIsNotNone(block)
                self.assertGreater(len(block.group()), 35)
                self.assertEqual(rt.THINK_BLOCK.sub("", before["value"]),
                                 rt.THINK_BLOCK.sub("", after["value"]))
        self.assertEqual(annotated, 105)
        self.assertEqual(rt.digest(path.read_bytes()), manifest["output_sha256"])
        for entry in manifest["evidence"]:
            for index in entry["evidence_indices"]:
                self.assertLess(index, entry["conversation_index"])


if __name__ == "__main__":
    unittest.main()
