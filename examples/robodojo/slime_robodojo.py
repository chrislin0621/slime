from examples.robodojo.paths import run_dir
import asyncio
import functools
import fcntl
import itertools
import json
import math
import os
import re
import secrets
import uuid
import time

from PIL import Image
from transformers import AutoProcessor
import requests

from examples.robodojo.episode_reward import HostOutcome
from examples.robodojo.online_protocol import boundary, digest, for_episode, score
from slime.utils.types import Sample
from examples.robodojo.top_p_replay import load as load_top_p


@functools.lru_cache(maxsize=1)
def processor_for(model):
    return AutoProcessor.from_pretrained(model, local_files_only=True)


def fingerprint(endpoint, group, model):
    root = run_dir()
    directory = root / "native-train" / os.environ.get("RD_PHASE", "two-card")
    lockfile = directory / f"serving-{group:06d}.lock"
    output = lockfile.with_suffix(".json")
    with lockfile.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if output.is_file():
            return
        tokenizer = processor_for(model).tokenizer
        prompts = ["Read instruction.md.", "What is the current task?", "How do I query the current observation?"]
        answers = []
        with requests.Session() as client:
            client.trust_env = False
            for prompt in prompts:
                text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
                payload = {"input_ids": tokenizer.encode(text, add_special_tokens=False), "return_logprob": True, "top_logprobs_num": 64, "logprob_start_len": -1, "sampling_params": {"temperature": 0, "max_new_tokens": 1, "top_k": 1}}
                response = client.post(endpoint, json=payload, timeout=180)
                response.raise_for_status()
                meta = response.json()["meta_info"]
                top = meta["output_top_logprobs"][0]
                if not top or meta.get("weight_version") is None:
                    raise ValueError("Missing serving fingerprint")
                answers.append({"version": str(meta["weight_version"]), "top": [[int(item[1]), float(item[0])] for item in top]})
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps({"group": group, "time": time.time(), "answers": answers}))
        temporary.replace(output)


def pack(args, sample, episode, receipt):
    data = json.loads((episode / "sample.json").read_bytes())
    layout = json.loads((episode / "layout.json").read_bytes())
    evidence = json.loads((episode / "host-final.json").read_bytes())
    if data["layout_sha256"] != layout["layout_sha256"] or layout["layout_sha256"] != sample.metadata["rd_layout_sha256"] or data["host"] != evidence:
        raise ValueError("Mismatched layout or native outcome")
    outcome = HostOutcome(layout["task"], evidence["valid"], evidence["native_ended"], evidence["native_success"], evidence["public_success"], data["turns"])
    config = for_episode(run_dir(), episode.name)
    if config is not None:
        if data.get("protocol_sha256") != digest(config) or not data.get("weight_versions"):
            raise ValueError("Sample was not collected under this frozen training protocol")
        expected_boundary = boundary(None if data["boundary"] == "policy_turn_limit" else data["boundary"], data["turns"], config)
        if expected_boundary != data["boundary"] or (data["boundary"] == "policy_turn_limit" and evidence["public_success"]):
            raise ValueError("Incorrect policy-turn termination label")
    reward = score(outcome, config)
    if reward != data["reward"]:
        raise ValueError("Native reward mismatch")
    processor = processor_for(args.hf_checkpoint)
    tokens = data["tokens"]
    mask = data["loss_mask"]
    probabilities = data["rollout_log_probs"]
    prompt_len = data["prompt_length"]
    if not (sum(mask) > 0 and len(tokens) - prompt_len == len(mask) == len(probabilities)) or any(value not in (0, 1) for value in mask):
        raise ValueError("Incomplete token metadata")
    if not all(math.isfinite(prob) and prob <= 1e-5 if flag else prob == 0 for flag, prob in zip(mask, probabilities, strict=True)):
        raise ValueError("Invalid old log probabilities")
    if sample.response_length or sample.tokens:
        raise ValueError("A fresh policy sample is required")
    top_p = getattr(args, "rollout_top_p", 1.0)
    replay = load_top_p(episode, data.get("top_p_replay"), top_p, tokens[prompt_len:], mask) if top_p != 1.0 else None
    sample.tokens = tokens[:prompt_len]
    position = 0
    for flag, group in itertools.groupby(mask):
        count = sum(1 for _ in group)
        end = position + count
        sample.append_response_tokens(args, tokens=tokens[prompt_len + position : prompt_len + end], log_probs=probabilities[position:end] if flag else None, trainable=bool(flag), update_terminal_info=False)
        position = end
    if replay is not None:
        import torch

        sample.rollout_top_p_token_ids, sample.rollout_top_p_token_offsets = map(torch.from_numpy, replay)
    sample.response = processor.tokenizer.decode(tokens[prompt_len:], skip_special_tokens=False)
    images = []
    for frame in data["frames"]:
        if not re.fullmatch(r"observations/[0-9]{6}/current_cam_[A-Za-z0-9_]+\.png", frame):
            raise ValueError("Invalid native image reference")
        with Image.open(episode / "workspace" / frame) as image:
            images.append(image.convert("RGB"))
    placeholder = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if any(token == placeholder and flag for token, flag in zip(tokens[prompt_len:], mask, strict=True)):
        raise ValueError("Policy generated a vision placeholder")
    if images:
        visual = processor.image_processor(images=images, return_tensors="pt")
        expected = int((visual.image_grid_thw.prod(dim=-1) // (processor.image_processor.merge_size**2)).sum())
        if expected != tokens.count(placeholder):
            raise ValueError("Vision tensor and actual rollout token count differ")
        sample.multimodal_train_inputs = dict(visual)
    elif placeholder in tokens:
        raise ValueError("Missing camera frames")
    sample.weight_versions = data.get("weight_versions", [])
    sample.reward = reward
    sample.status = Sample.Status.TRUNCATED if data["boundary"] in ("context_limit", "policy_turn_limit") else Sample.Status.COMPLETED
    sample.metadata = {**sample.metadata, "rd_episode": episode.name, "rd_receipt": receipt, "rd_turns": outcome.committed_turns, "rd_native_success": outcome.public_success, "rd_images": len(images), "rd_protocol_sha256": digest(config)}
    sample.metadata["rd_boundary"] = data["boundary"]
    return sample


async def generate(args, sample, sampling_params, evaluation=False):
    root = run_dir()
    if os.environ.get("RD_PHASE") != "eight-card":
        raise ValueError("The production RoboDojo adapter requires RD_PHASE=eight-card")
    if evaluation or args.partial_rollout or getattr(args, "use_score_centering", False):
        raise ValueError("The RoboDojo adapter requires complete non-evaluation GRPO samples without sampler top-k replay")
    if (float(sampling_params["temperature"]), float(sampling_params.get("top_p", 1))) != (0.8, 0.95):
        raise ValueError("Slime and RoboDojo decoding settings must match")
    endpoint = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    await asyncio.to_thread(fingerprint, endpoint, int(sample.group_index), args.hf_checkpoint)
    receipt = uuid.uuid4().hex
    request = {"layout": sample.metadata["rd_layout_sha256"], "endpoint": endpoint, "request_id": receipt, "seed": secrets.randbelow(2**29) + 1}
    reader, writer = await asyncio.open_unix_connection(str(root / "broker.sock"))
    try:
        writer.write(json.dumps(request).encode() + b"\n")
        await writer.drain()
        result = json.loads(await asyncio.wait_for(reader.readline(), timeout=60500 if os.environ.get("RD_PHASE") == "eight-card" else 18000))
    finally:
        writer.close()
        await writer.wait_closed()
    if result.get("request_id") != receipt or not re.fullmatch(r"e[0-9]{6}", result.get("episode", "")):
        raise RuntimeError(f"No valid live episode for receipt: {result}")
    if result.get("disposition") == "exclude_group":
        from examples.robodojo.rollout_validity import excluded_sample

        return excluded_sample(args, sample, result, request, root)
    packed = await asyncio.to_thread(pack, args, sample, root / result["episode"], receipt)
    if len(packed.weight_versions) != 1:
        raise RuntimeError("Expected one recorded sampling weight version")
    record = {"phase": os.environ.get("RD_PHASE", "two-card"), "group": int(packed.group_index), "index": int(packed.index), "versions": packed.weight_versions, "reward": packed.reward, "time": time.time(), "episode": result["episode"], "receipt": receipt, "layout": packed.metadata["rd_layout_sha256"]}
    record["protocol_sha256"] = packed.metadata["rd_protocol_sha256"]
    record["turns"] = packed.metadata["rd_turns"]
    record["native_success"] = packed.metadata["rd_native_success"]
    record["task"] = packed.metadata["rd_task"]
    record["boundary"] = packed.metadata["rd_boundary"]
    if packed.rollout_top_p_token_ids is not None:
        record["top_p_candidates"] = len(packed.rollout_top_p_token_ids)
    target = root / "receipts" / receipt / "slime.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(record))
    pending.replace(target)
    return packed
