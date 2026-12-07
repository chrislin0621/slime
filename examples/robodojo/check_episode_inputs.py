"""Compare the proposed policy inputs to the original complete SFT episodes (CPU only)."""

import hashlib
import json
from collections import Counter


from examples.robodojo.paths import DATA

BUNDLE = DATA / "robodojo_rd310_reproduction_v2_20261203"
ROLL = DATA / "robodojo_rollouts_20261201003150_success250"
MEMORY = DATA / "robodojo_memory_batch0035_rd310_full_index"


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def render_instruction(task, execution_budget, native_limit):
    if task not in {"build_tower", "classify_objects", "deposit_coin", "pick_from_conveyor_by_image", "sweep_blocks"}:
        raise ValueError(f"Not a logical five-task recipe: {task!r}")
    if any(type(value) is not int or value <= 0 for value in (execution_budget, native_limit)):
        raise ValueError("Require positive integer execution and native action budgets")
    historical = (BUNDLE / "prompts/memory_navigation_historical.md").read_bytes()
    oss = (BUNDLE / "prompts/memory_navigation_oss.md").read_bytes()
    template = (BUNDLE / "task_inputs" / task / "test.md").read_bytes()
    if not template.endswith(historical):
        raise ValueError("Unexpected navigation suffix")
    rendered = (template[: -len(historical)] + oss).replace(b"{{EXECUTION_BUDGET}}", str(execution_budget).encode())
    return rendered.replace(b"{{NATIVE_ACTION_LIMIT}}", str(native_limit).encode())


def main():
    spec = load(BUNDLE / "reproduction-spec.json")
    startup = (BUNDLE / "prompts/cli_startup_prompt.txt").read_text().strip()
    expected_memory = {**spec["memory_body_sha256"], **spec["oss_index_sha256"]}
    assert len(expected_memory) == 787
    for rel, expected in expected_memory.items():
        assert sha((MEMORY / rel).read_bytes()) == expected, rel
    snapshot = load(MEMORY / "provenance.json")["frozen_snapshot_id"]
    counts = Counter()
    signatures = {}
    for row in map(json.loads, (ROLL / "manifest.jsonl").read_text().splitlines()):
        episode = ROLL / row["source_path"]
        workspace = episode / "assets/workspace"
        task = row["task"]
        inputs = BUNDLE / "task_inputs" / task
        assert load(episode / "meta.json")["memory_snapshot"]["snapshot_id"] == snapshot
        limits = load(episode / "assets/result.json")
        instruction = render_instruction(task, limits["execution_budget"], limits["native_action_limit"])
        assert instruction == (workspace / "instruction.md").read_bytes(), row["trajectory_id"]
        recipe = (BUNDLE / "runtime/tasks/RoboDojo/recipe" / f"{task}.md").read_bytes()
        assert sha(recipe) == load(BUNDLE / "recipe_provenance" / f"{task}.json")["sha256"]
        assert instruction.count(b"<!-- TASK RECIPE BEGIN -->") == 1 and recipe in instruction
        assert b"{{EXECUTION_BUDGET}}" not in instruction and b"{{NATIVE_ACTION_LIMIT}}" not in instruction
        for rel in ("scripts/env.py", "primitives/primitives.md"):
            assert (workspace / rel).read_bytes() == (inputs / rel).read_bytes()
        messages = load(episode / "conversation.jsonl")["messages"]
        assert any(message["role"] == "user" and message["content"].strip() == startup for message in messages)
        counts[task] += 1
        signatures.setdefault(task, set()).add(sha(instruction))
    assert len(counts) == 5 and set(counts.values()) == {50}
    assert all(len(digests) == 1 for digests in signatures.values())
    print(json.dumps({"verified_episodes": sum(counts.values()), "memory_files": len(expected_memory), "memory_snapshot": snapshot, "profile": "oss_full", "navigation": "oss", "instruction_sha256": {task: next(iter(digests)) for task, digests in signatures.items()}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
