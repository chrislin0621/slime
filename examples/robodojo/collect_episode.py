from examples.robodojo.paths import run_dir
import argparse
import base64
import io
import json
import os
import socket
import time

import requests
from PIL import Image
from transformers import AutoProcessor

from examples.robodojo.episode_reward import HostOutcome, validate_policy_turn
from examples.robodojo.episode_boundary import finalize
from examples.robodojo.episode_health import atomic_json, check_native
from examples.robodojo.episode_routing import pin_episode
from examples.robodojo.exact_prompt import expand_camera_tokens, verify_prompt
from examples.robodojo.online_protocol import boundary, digest, for_episode, score
from examples.robodojo.policy_tools import PolicyTools, decode_calls
from examples.robodojo.top_p_replay import Replay, SAMPLING_P, request_support


def finish(episode):
    if not (episode / "host-final.json").is_file():
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(30)
                conn.connect(str(episode / "session.sock"))
                conn.sendall(b'{"op":"finish"}\n')
                conn.shutdown(socket.SHUT_WR)
                conn.recv(16384)
        except (ConnectionRefusedError, FileNotFoundError):
            pass
    for _ in range(120):
        if (episode / "host-final.json").exists():
            return json.loads((episode / "host-final.json").read_bytes())
        time.sleep(0.25)
    raise RuntimeError("Missing host-verified outcome; do not train")


def collect(episode, endpoint, sampling_seed):
    root = run_dir()
    config = for_episode(root, episode.name)
    prefix = json.loads((root / "first-turn.json").read_text())
    processor = AutoProcessor.from_pretrained(prefix["model"], local_files_only=True)
    tokenizer = processor.tokenizer
    stop_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    camera_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    short = list(prefix["prompt_ids"])
    expanded = list(short)
    train_mask = []
    old_probs = []
    frames = []
    images = []
    client = requests.Session()
    client.trust_env = False
    tools = PolicyTools(episode, root / "frozen-readable", tokenizer)
    ready = json.loads((episode / "ready.json").read_bytes())
    reason = None
    turns = 0
    ctx = 131072
    versions = set()
    replay = Replay() if os.environ.get("RD_PHASE") in ("two-card", "eight-card") else None
    (episode / "turns.jsonl").touch(exist_ok=False)
    try:
        route = None
        if os.environ.get("RD_PHASE") == "eight-card":
            if os.environ.get("RD_MANAGED_ROLLOUT") != "1":
                raise RuntimeError("Eight-card sampling requires an exclusive broker slot")
            route = pin_episode(client, endpoint, int(os.environ["RL_PARALLEL_SLOT"]), prefix["model"])
            endpoint = route.endpoint
            atomic_json(episode / "serving-route.json", {"episode": episode.name, "pinned_epoch": time.time(), **route.record()})
        while not reason:
            if (episode / "terminal.json").exists():
                reason = "native_or_finished"
                break
            check_native(episode, ready)
            room = ctx - len(expanded) - 1
            if room <= 0:
                reason = "context_limit"
                break
            payload = {"input_ids": short, "return_logprob": True, "logprob_start_len": -1, "sampling_params": {"temperature": 0.8, "top_p": SAMPLING_P, "max_new_tokens": min(4096, room), "sampling_seed": sampling_seed + turns, "stop_token_ids": [stop_id]}}
            if replay is not None:
                request_support(payload["sampling_params"])
            if config is not None:
                payload["return_prompt_token_ids"] = True
            if images:
                payload["image_data"] = images
            request_ns = time.monotonic_ns()
            response = client.post(endpoint, json=payload, timeout=540, allow_redirects=route is None)
            if (route is not None and response.status_code != 200) or not response.ok:
                raise RuntimeError(f"SGLang {response.status_code}: {response.text[:400]}")
            value = response.json()
            meta = value["meta_info"]
            committed_ns = time.monotonic_ns()
            if (episode / "terminal.json").exists() and json.loads((episode / "terminal.json").read_bytes())["monotonic_ns"] <= committed_ns:
                reason = "native_or_finished"
                break
            if route is not None:
                route.attest(meta)
            if meta.get("weight_version") is not None:
                versions.add(str(meta["weight_version"]))
                for span in meta.get("weight_versions", []):
                    versions.add(str(span["version"] if isinstance(span, dict) else span[0]))
                if len(versions) > 1:
                    raise RuntimeError("Serving policy changed during episode")
            if config is not None:
                verify_prompt(value, expanded)
            elif meta["prompt_tokens"] != len(expanded):
                raise RuntimeError(f"Vision/prompt token mismatch: {meta['prompt_tokens']} != {len(expanded)}")
            pairs = meta["output_token_logprobs"]
            ids = [item[1] for item in pairs]
            logp = [item[0] for item in pairs]
            validate_policy_turn(ids, logp)
            if config is not None and value.get("output_ids") != ids:
                raise RuntimeError("Sampled output IDs do not match the IDs of their old log probabilities")
            replay_count = replay.policy(meta, ids, logp) if replay is not None else None
            short.extend(ids)
            expanded.extend(ids)
            train_mask.extend([1] * len(ids))
            old_probs.extend(logp)
            turns += 1
            seen = []
            labels = []
            calls = decode_calls(value["text"])
            for kind, args in calls:
                try:
                    result = tools.execute(kind, args, seen)
                except (ValueError, FileNotFoundError) as exc:
                    result = "Tool error: " + str(exc)
                labels.append((kind, result))
            with (episode / "turns.jsonl").open("a") as trace:
                route_trace = {"serving_endpoint": endpoint, "cached_tokens": meta.get("cached_tokens")} if route is not None else {}
                if replay_count is not None:
                    route_trace["top_p_candidate_count"] = replay_count
                print(
                    json.dumps(
                        {
                            "turn": turns,
                            "request_monotonic_ns": request_ns,
                            "committed_monotonic_ns": committed_ns,
                            "tools_finished_monotonic_ns": time.monotonic_ns(),
                            "output_tokens": len(ids),
                            "prompt_tokens": meta["prompt_tokens"],
                            "text": value["text"],
                            "tools": [kind for kind, args in calls],
                            "weight_versions": sorted(versions),
                            "image_paths": [path for path, data in seen],
                            "responses": [result for kind, result in labels],
                            **route_trace,
                        },
                        ensure_ascii=False,
                    ),
                    file=trace,
                )
            terminal = (episode / "host-final.json").is_file()
            if not terminal:
                status = json.loads((episode / "session-result.json").read_text())
                terminal = status["closed"]
            natural = "native_or_finished" if terminal else "no_tool" if not calls else None
            reason = boundary(natural, turns, config)
            if reason:
                break
            sections = ["\n" if ids[-1] == stop_id else "<|im_end|>\n", "<|im_start|>user\n"]
            result_text = "\n".join("<tool_response>\n" + response + "\n</tool_response>" for kind, response in labels)
            sections.extend([result_text, "<|im_end|>\n", "<|im_start|>assistant\n"])
            compact_ids = [token for section in sections for token in tokenizer.encode(section, add_special_tokens=False)]
            if seen:
                vision = [Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB") for _, data in seen]
                grids = processor.image_processor(images=vision, return_tensors="pt").image_grid_thw
                counts = (grids.prod(dim=-1) // processor.image_processor.merge_size**2).tolist()
                material = expand_camera_tokens(compact_ids, camera_id, counts)
            else:
                material = compact_ids
            if len(expanded) + len(material) + 1 >= ctx:
                reason = "context_limit"
                break
            short.extend(compact_ids)
            expanded.extend(material)
            old_probs.extend([0.0] * len(material))
            train_mask.extend([0] * len(material))
            if replay is not None:
                replay.observation(len(material))
            images.extend(data for _, data in seen)
            frames.extend(path for path, _ in seen)
        reason, evidence = finalize(episode, tools, reason, turns, finish)
        if not len(train_mask) == len(old_probs) == len(expanded) - len(prefix["prompt_ids"]):
            raise RuntimeError("Token alignment failed")
        row = json.loads((episode / "layout.json").read_bytes())
        outcome = HostOutcome(row["task"], evidence["valid"], evidence["native_ended"], evidence["native_success"], evidence["public_success"], turns)
        report = {
            "prompt_length": len(prefix["prompt_ids"]),
            "tokens": expanded,
            "loss_mask": train_mask,
            "rollout_log_probs": old_probs,
            "frames": frames,
            "turns": turns,
            "boundary": reason,
            "host": evidence,
            "reward": score(outcome, config),
            "layout_sha256": row["layout_sha256"],
            "sampling_seed": sampling_seed,
            "protocol_sha256": digest(config),
        }
        report["weight_versions"] = sorted(versions)
        if replay is not None:
            report["top_p_replay"] = replay.save(episode, expanded[len(prefix["prompt_ids"]) :], train_mask)
        if route is not None:
            report["serving_route"] = route.record()
        temp = episode / "sample.tmp"
        temp.write_text(json.dumps(report))
        temp.rename(episode / "sample.json")
        print("verified native episode", episode.name, "turns", turns, "reward", report["reward"], "boundary", reason, flush=True)
    finally:
        tools.close()
        client.close()
        if not (episode / "host-final.json").exists():
            finish(episode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("episode")
    parser.add_argument("--endpoint", default="http://127.0.0.1:21749/generate")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    collect(run_dir() / args.episode, args.endpoint, args.seed)
