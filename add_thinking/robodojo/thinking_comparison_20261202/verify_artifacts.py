#!/usr/bin/env python3
"""Offline full-output integrity checks; no API calls or original-file writes."""

import argparse
import copy
from pathlib import Path
import re

import compare_thinking as ct


def verify(require_comparison=False):
    source_path = ct.ROOT.parent / "robodojo_train_1.txt"
    source = ct.rt.load_json(source_path)
    plan = ct.rt.load_json(ct.ROOT / "experiment_plan.json")
    source_hash = ct.rt.digest(source_path.read_bytes())
    if source_hash != plan["source_sha256"]:
        raise ValueError("The original input changed during the experiment")
    specs = ct.specs(source)
    targets = [s["conversation_index"] for s in specs]
    image_hashes = [ct.rt.digest(Path(p).read_bytes()) for p in source["images"]]
    completed = []
    for folder in sorted((ct.ROOT / "models").iterdir()):
        manifest_path = folder / "generation_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = ct.rt.load_json(manifest_path)
        entries = ct.validate_entries({"thinking": manifest["entries"]}, specs)
        output_path = folder / "trajectory_with_thinking.txt"
        output = ct.rt.load_json(output_path)
        expected = ct.rt.insert_annotations(source, entries)
        if output != expected:
            raise ValueError(f"Non-thinking content or annotations changed: {folder.name}")
        if ct.rt.digest(output_path.read_bytes()) != manifest["output_sha256"]:
            raise ValueError(f"Output hash mismatch: {folder.name}")
        if manifest["image_sha256_in_order"] != image_hashes:
            raise ValueError(f"Original image hash mismatch: {folder.name}")
        if manifest["input_sha256"] != ct.rt.digest(ct.rt.json_bytes(source)):
            raise ValueError(f"Manifest source mismatch: {folder.name}")
        restored = copy.deepcopy(output)
        for i in targets:
            block = re.search(r"<think>\s*(.*?)\s*</think>", output["conversations"][i]["value"], re.S)
            if not block or not block.group(1).strip():
                raise ValueError(f"Empty rationale in {folder.name} at {i}")
            old = source["conversations"][i]["value"]
            empty = ct.rt.EMPTY_THINK.match(old)
            restored["conversations"][i]["value"] = (
                old[:empty.end()] + ct.rt.THINK_BLOCK.sub("", output["conversations"][i]["value"], count=1))
        if restored != source:
            raise ValueError(f"Failed full-source reconstruction: {folder.name}")
        completed.append({"model": folder.name, "annotated_messages": len(entries),
                          "only_think_blocks_changed": True, "all_length_floors_pass": True,
                          "all_evidence_indices_are_earlier": True,
                          "images_unchanged": len(image_hashes),
                          "output_sha256": manifest["output_sha256"],
                          "metrics": ct.length_metrics(entries, specs)})
    result_path = ct.ROOT / "comparison_results.json"
    recommended_verified = False
    if result_path.is_file():
        result = ct.rt.load_json(result_path)
        best = ct.ROOT / "models" / result["recommended_model"] / "trajectory_with_thinking.txt"
        if (ct.ROOT / "recommended_trajectory.txt").read_bytes() != best.read_bytes():
            raise ValueError("The recommended file does not match the selected model")
        if len(completed) < 2:
            raise ValueError("A model comparison requires at least two complete outputs")
        recommended_verified = True
    if require_comparison and not recommended_verified:
        raise ValueError("Comparison/recommendation is not complete")
    summary = {"source_sha256": source_hash, "source_unchanged": True,
               "source_messages": len(source["conversations"]),
               "source_images": len(image_hashes), "completed_models": completed,
               "recommended_file_verified": recommended_verified,
               "scope": "Structural and length checks only; semantic factuality requires separate review."}
    ct.rt.checkpoint(ct.ROOT / "integrity_validation.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-comparison", action="store_true")
    args = parser.parse_args()
    print(ct.rt.json_bytes(verify(args.require_comparison), pretty=True).decode(), end="")
