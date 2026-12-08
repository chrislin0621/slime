"""Independent source-to-deliverable checks; never execute recorded tool calls."""

import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ConvertedTrajectoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "robodojo_train_1.txt"
        cls.data = load_json(cls.path)
        cls.manifest = load_json(ROOT / "robodojo_train_1.manifest.json")
        cls.records = [json.loads(line) for line in Path(cls.manifest["source_session"]).read_bytes().splitlines()]
        cls.responses = [r for r in cls.records if r["type"] == "response_item"]
        cls.by_ordinal = {r["ordinal"]: r for r in cls.responses}

    def test_schema_and_roles(self):
        template = load_json(Path(self.manifest["format_template"]))
        self.assertEqual(set(self.data), set(template))
        self.assertEqual(self.data["task_name"], "build_tower")
        self.assertEqual(self.data["source"], "gt-6.1-sol-zl")
        messages = self.data["conversations"]
        self.assertEqual(len(messages), 212)
        self.assertEqual(Counter(m["from"] for m in messages),
                         Counter(system=1, human=106, gpt=105))
        self.assertEqual(messages[0]["from"], "system")
        self.assertEqual(messages[-1]["from"], "gpt")
        for message in messages:
            self.assertEqual(set(message), {"from", "value"})
            self.assertIsInstance(message["value"], str)
            if message["from"] == "gpt":
                self.assertTrue(message["value"].startswith("<think>\n\n</think>\n\n"))

    def test_tool_arguments_round_trip(self):
        expected = [r["payload"] for r in self.responses if r["payload"]["type"] == "function_call"]
        actual = []
        pattern = r"<tool_call>\n<function=([^>\n]+)>\n(.*?)\n</function>\n</tool_call>"
        for message in self.data["conversations"][1:]:
            if message["from"] != "gpt":
                continue
            for name, body in re.findall(pattern, message["value"], re.S):
                params = re.findall(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>", body, re.S)
                actual.append((name, params))
        self.assertEqual(len(actual), 121)
        for original, (name, params) in zip(expected, actual):
            self.assertEqual(name, original["name"])
            arguments = json.loads(original["arguments"])
            restored = {key: value if isinstance(arguments[key], str) else json.loads(value)
                        for key, value in params}
            self.assertEqual(restored, arguments)

    def test_all_text_and_order_preserved(self):
        mapping = self.manifest["event_map"]
        expected_ordinals = [r["ordinal"] for r in self.responses
                             if r["payload"]["type"] != "reasoning"
                             and r["payload"].get("role") != "developer"]
        self.assertEqual([m["ordinal"] for m in mapping], expected_ordinals)
        indices = [m["conversation_index"] for m in mapping]
        self.assertEqual(indices, sorted(indices))
        text_outputs = 0
        for entry in mapping:
            payload = self.by_ordinal[entry["ordinal"]]["payload"]
            converted = self.data["conversations"][entry["conversation_index"]]
            if payload["type"] == "message":
                text = "\n".join(c["text"] for c in payload["content"])
                if payload["role"] == "user":
                    self.assertEqual(converted["value"], text)
                else:
                    self.assertIn(text, converted["value"])
            elif payload["type"] == "function_call_output" and isinstance(payload["output"], str):
                text_outputs += 1
                self.assertEqual(converted["from"], "human")
                self.assertIn("<tool_response>\n" + payload["output"] + "\n</tool_response>", converted["value"])
        self.assertEqual(text_outputs, 80)
        meta = next(r["payload"] for r in self.records if r["type"] == "session_meta")
        self.assertIn(meta["base_instructions"]["text"], self.data["conversations"][0]["value"])

    def test_exact_image_bytes_and_order(self):
        source = []
        for record in self.responses:
            payload = record["payload"]
            if payload["type"] != "function_call_output" or not isinstance(payload["output"], list):
                continue
            for block in payload["output"]:
                if block["type"] == "input_image":
                    source.append(base64.b64decode(block["image_url"].split(",", 1)[1], validate=True))
        self.assertEqual(len(source), 41)
        self.assertEqual(len(self.data["images"]), 41)
        self.assertEqual(sum(m["value"].count("<image>") for m in self.data["conversations"][1:]), 41)
        for original, target, entry in zip(source, self.data["images"], self.manifest["image_map"]):
            self.assertEqual(Path(target).read_bytes(), original)
            self.assertEqual(digest(original), entry["sha256"])
            self.assertTrue(entry["matches_source_png"])
            self.assertEqual((entry["width"], entry["height"]), (640, 480))

    def test_integrity_and_success(self):
        self.assertEqual(digest(self.path.read_bytes()), self.manifest["output_sha256"])
        source_path = Path(self.manifest["source_session"])
        self.assertEqual(digest(source_path.read_bytes()), self.manifest["source_session_sha256"])
        self.assertTrue(self.manifest["native_success"])
        self.assertTrue(self.manifest["replay_success"])
        self.assertEqual(self.manifest["executions"], 24)
        self.assertEqual(self.manifest["native_steps"], 1038)
        reasoning = [r["payload"] for r in self.responses if r["payload"]["type"] == "reasoning"]
        self.assertEqual(len(reasoning), 55)
        for item in reasoning:
            self.assertFalse(item.get("summary"))
            self.assertNotIn(item["encrypted_content"], self.path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
