import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from .episode_workspace import stage_memory
from .online_protocol import digest, validate
from .paths import HERE, run_dir


def read(path):
    return json.loads(path.read_bytes())


def check_inputs():
    protocol = validate(read(HERE / "config/protocol.json"))
    tasks = set(protocol["task_efficiency_budget"])
    splits = {}
    seen_hashes, seen_seeds = set(), set()
    for name, count in [("train", 514), ("validation", 50), ("test25", 25), ("random_extension", 86)]:
        rows = list(map(json.loads, (HERE / "splits" / f"{name}.jsonl").read_text().splitlines()))
        hashes = {row["layout_sha256"] for row in rows}
        seeds = {(row["env_task"], row["seed"]) for row in rows}
        if not (len(rows) == len(hashes) == len(seeds) == count) or hashes & seen_hashes or seeds & seen_seeds:
            raise ValueError(f"Duplicate or overlapping layouts in {name}")
        if not {row["task"] for row in rows} <= tasks:
            raise ValueError(f"Unknown task in {name}")
        seen_hashes.update(hashes)
        seen_seeds.update(seeds)
        splits[name] = rows
    return protocol, splits


def prompts(rows, messages):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    generator = random.Random(20261204)
    for pool in tasks.values():
        generator.shuffle(pool)
    for position in range(max(map(len, tasks.values()))):
        names = sorted(tasks)
        generator.shuffle(names)
        for task in names:
            pool = tasks[task]
            row = pool[position % len(pool)]
            yield {"prompt": messages, "metadata": {"rd_layout_sha256": row["layout_sha256"], "rd_task": task}}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, model, protocol, splits):
    from tokenizers import Tokenizer

    if root.exists() or len(os.fsencode(root / "e100000/session.sock")) >= 108:
        raise ValueError("Use a new, short RD_RUN; never reuse an existing run or historical receipts")
    weights = read(model / "model.safetensors.index.json")["weight_map"]
    if not weights or not all((model / part).is_file() for part in set(weights.values())):
        raise ValueError("Incomplete HF checkpoint")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    messages = read(HERE / "config/prompt.json")
    pieces = [piece for message in messages for piece in (f"<|im_start|>{message['role']}\n", message["content"].strip(), "<|im_end|>\n")]
    pieces.append("<|im_start|>assistant\n")
    ids = [token for piece in pieces for token in tokenizer.encode(piece, add_special_tokens=False).ids]
    root.mkdir(mode=0o700, parents=True)
    for directory in ["native-train/eight-card", "step372-calibration", "v1", "receipts"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    for path in ["step372-calibration/training-protocol.json", "v1/requested-protocol.json"]:
        (root / path).write_text(json.dumps(protocol))
    prefix = {"model": str(model), "prefix_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(), "prompt_ids": ids}
    (root / "first-turn.json").write_text(json.dumps(prefix))
    target = root / "native-train/train.jsonl"
    with target.open("x") as stream:
        for row in prompts(splits["train"], messages):
            print(json.dumps(row), file=stream)
    stage_memory(root / "frozen-readable")
    manifest = {"model": str(model), "prefix_tokens": len(ids), "protocol_sha256": digest(protocol), "train_sha256": file_hash(target), "prefix_file_sha256": file_hash(root / "first-turn.json")}
    (root / "prepared.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol, splits = check_inputs()
    if not args.check:
        prepare(run_dir(), Path(os.environ["RD_MODEL"]).resolve(strict=True), protocol, splits)
    print(json.dumps({"split_sizes": {name: len(rows) for name, rows in splits.items()}, "training_prompts": sum(1 for _ in prompts(splits["train"], [])), "protocol": protocol}, indent=2))


if __name__ == "__main__":
    main()
