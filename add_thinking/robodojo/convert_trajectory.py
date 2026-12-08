#!/usr/bin/env python3
"""Convert a recorded RoboDojo agent session to the supplied training schema.

This is an offline data conversion: no recorded command is executed, and the
source episode is never modified. Only images actually returned to the agent
are exported, in tool-response order. Encrypted reasoning is not reconstructed.
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_new(path, data):
    """Allow identical reruns, but never overwrite a different existing file."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def tool_call_text(payload):
    arguments = json.loads(payload["arguments"])
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    lines = ["<tool_call>", f"<function={payload['name']}>"]
    for name, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        lines.extend([f"<parameter={name}>", text, "</parameter>"])
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def message_text(payload):
    parts = payload["content"]
    if any(p["type"] not in {"input_text", "output_text"} for p in parts):
        raise ValueError("Unsupported non-text message content")
    return "\n".join(p["text"] for p in parts)


def system_text(template, session_meta, developer_messages, effort, tool_names):
    # The session stores base/developer instructions, but not tool JSON schemas.
    # Reuse only the actually-used tool schemas from the supplied format example.
    example = template["conversations"][0]
    if example["from"] != "system":
        raise ValueError("Template must start with a system message")
    match = re.search(r"<tools>\n(.*?)\n</tools>", example["value"], re.S)
    if not match:
        raise ValueError("Template is missing its tool declarations")
    decoder = json.JSONDecoder()
    remaining = match.group(1).strip()
    schemas = []
    while remaining:
        schema, end = decoder.raw_decode(remaining)
        if schema["function"]["name"] in tool_names:
            schemas.append(schema)
        remaining = remaining[end:].lstrip()
    if {s["function"]["name"] for s in schemas} != tool_names:
        raise ValueError("Template does not declare all recorded tools")
    prefix = example["value"].split("# Tools", 1)[0].strip()
    prefix = re.sub(r"Reasoning effort is set to \w+\.",
                    f"Reasoning effort is set to {effort}.", prefix, count=1)
    declarations = "\n".join(json.dumps(s, ensure_ascii=False) for s in schemas)
    base = session_meta["base_instructions"]["text"]
    result = f"{prefix}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{declarations}\n</tools>\n\n{base}"
    for message in developer_messages:
        result += "\n\n<developer>\n" + message_text(message) + "\n</developer>"
    return result


def convert(episode, template_path, output):
    episode = episode.resolve(strict=True)
    output = output.resolve()
    template_path = template_path.resolve(strict=True)
    session_path = episode / "agent/session.jsonl"
    session_bytes = session_path.read_bytes()
    records = [json.loads(line) for line in session_bytes.splitlines() if line.strip()]
    ordinals = [r["ordinal"] for r in records]
    if ordinals != sorted(set(ordinals)):
        raise ValueError("Source ordinals are duplicated or out of order")
    template = read_json(template_path)
    result = read_json(episode / "result.json")
    collection = read_json(episode / "collection.json")
    identity = read_json(episode / "identity.json")
    replay = result["final_replay"]
    if not (result["success"] and result["valid"] and replay["complete"]
            and replay["success"] and replay["ok"]):
        raise ValueError("Source is not a valid, replay-verified success")

    meta = next(r["payload"] for r in records if r["type"] == "session_meta")
    context = next(r["payload"] for r in records if r["type"] == "turn_context")
    response_records = [r for r in records if r["type"] == "response_item"]
    calls = {r["payload"]["call_id"]: r["payload"] for r in response_records
             if r["payload"]["type"] == "function_call"}
    call_records = [r for r in response_records if r["payload"]["type"] == "function_call"]
    if len(calls) != len(call_records):
        raise ValueError("Duplicate tool call IDs")
    developers = [r["payload"] for r in response_records
                  if r["payload"]["type"] == "message" and r["payload"]["role"] == "developer"]
    first_user_ordinal = next(r["ordinal"] for r in response_records
                             if r["payload"]["type"] == "message" and r["payload"]["role"] == "user")
    if any(r["ordinal"] > first_user_ordinal for r in response_records
           if r["payload"]["type"] == "message" and r["payload"]["role"] == "developer"):
        raise ValueError("Later developer messages must not be moved to the initial system prompt")

    groups = []
    images = []
    image_data = {}
    image_map = []
    event_map = []
    seen_calls = set()
    seen_outputs = set()
    reasoning_count = 0
    encrypted_count = 0
    tool_counts = Counter()

    def append(kind, text, record):
        # Keep initial user messages separate, matching the format example.
        if kind != "user" and groups and groups[-1]["kind"] == kind:
            group = groups[-1]
        else:
            group = {"kind": kind, "parts": [], "ordinals": []}
            groups.append(group)
        group["parts"].append(text)
        group["ordinals"].append(record["ordinal"])
        index = len(groups)  # conversation[0] is the system prompt
        event_map.append({"ordinal": record["ordinal"], "type": record["payload"]["type"],
                          "call_id": record["payload"].get("call_id"), "conversation_index": index})

    for record in response_records:
        payload = record["payload"]
        kind = payload["type"]
        if kind == "reasoning":
            reasoning_count += 1
            encrypted_count += bool(payload.get("encrypted_content"))
            if payload.get("summary") or payload.get("content"):
                raise ValueError("Readable reasoning is present; do not silently drop it")
            continue
        if kind == "message":
            role = payload["role"]
            if role == "developer":
                continue
            if role not in {"assistant", "user"}:
                raise ValueError(f"Unsupported message role: {role}")
            append("gpt" if role == "assistant" else "user", message_text(payload), record)
        elif kind == "function_call":
            seen_calls.add(payload["call_id"])
            tool_counts[payload["name"]] += 1
            append("gpt", tool_call_text(payload), record)
        elif kind == "function_call_output":
            call_id = payload["call_id"]
            if call_id not in seen_calls or call_id in seen_outputs:
                raise ValueError("Missing, duplicate or out-of-order tool response")
            seen_outputs.add(call_id)
            response = payload["output"]
            if isinstance(response, str):
                body = response  # Includes original CLI truncation, errors and timing.
            elif isinstance(response, list):
                pieces = []
                for block in response:
                    if block["type"] in {"input_text", "output_text", "text"}:
                        pieces.append(block["text"])
                        continue
                    if block["type"] != "input_image":
                        raise ValueError(f"Unsupported tool output block: {block['type']}")
                    prefix = "data:image/png;base64,"
                    if not block["image_url"].startswith(prefix):
                        raise ValueError("Only recorded inline PNG images are supported")
                    raw = base64.b64decode(block["image_url"][len(prefix):], validate=True)
                    if raw[:8] != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("Invalid PNG image")
                    digest = sha256(raw)
                    asset = output.parent / "assets/images" / f"{digest}.png"
                    images.append(str(asset))
                    image_data[asset] = raw
                    args = json.loads(calls[call_id]["arguments"])
                    original = args.get("path")
                    original_sha = None
                    if original and original.startswith("/workspace/"):
                        local = episode / "workspace" / original[len("/workspace/"):]
                        if local.is_file():
                            original_sha = sha256(local.read_bytes())
                    width, height = struct.unpack(">II", raw[16:24])
                    image_map.append({"index": len(images) - 1, "call_id": call_id,
                                      "ordinal": record["ordinal"], "source_path": original,
                                      "path": str(asset), "sha256": digest,
                                      "source_png_sha256": original_sha,
                                      "matches_source_png": digest == original_sha,
                                      "width": width, "height": height,
                                      "detail": block.get("detail")})
                    pieces.append("<image>")
                body = "\n".join(pieces)
            else:
                raise ValueError("Unsupported tool output type")
            append("tool", "<tool_response>\n" + body + "\n</tool_response>", record)
        else:
            raise ValueError(f"Unsupported response item: {kind}")
    if seen_calls != seen_outputs:
        raise ValueError("Some tool calls have no response")

    conversations = [{"from": "system", "value": system_text(
        template, meta, developers, context["effort"], set(tool_counts))}]
    for group in groups:
        text = "\n".join(group["parts"])
        if group["kind"] == "gpt":
            text = "<think>\n\n</think>\n\n" + text
        conversations.append({"from": "gpt" if group["kind"] == "gpt" else "human", "value": text})
    campaign = episode.parents[3].name.split("_", 1)[0]
    training = {"id": f"traj_{campaign}_robodojo_{identity['task']}_{identity['index']:05d}_{identity['model_label']}",
                "task_name": identity["task"], "source": context["model"],
                "conversations": conversations, "images": images}
    if set(training) != set(template):
        raise ValueError("Top-level keys differ from the format example")
    if any(set(m) != {"from", "value"} for m in conversations):
        raise ValueError("Invalid conversation schema")
    if sum(m["value"].count("<image>") for m in conversations[1:]) != len(images):
        raise ValueError("Image placeholders do not match the image list")
    if sum(m["value"].count("<tool_call>") for m in conversations[1:]) != len(calls):
        raise ValueError("Tool call serialization count mismatch")
    if sum(m["value"].count("<tool_response>") for m in conversations[1:]) != len(seen_outputs):
        raise ValueError("Tool response serialization count mismatch")
    if conversations[-1]["from"] != "gpt":
        raise ValueError("Trajectory must end with the original assistant final answer")

    encoded = (json.dumps(training, ensure_ascii=False) + "\n").encode("utf-8")
    manifest = {"format": "robotwin_train_1-compatible-v1", "output": str(output),
                "output_sha256": sha256(encoded), "source_episode": str(episode),
                "source_session": str(session_path), "source_session_sha256": sha256(session_bytes),
                "format_template": str(template_path), "format_template_sha256": sha256(template_path.read_bytes()),
                "model": context["model"], "seed": identity["seed"], "task_name": identity["task"],
                "native_success": result["success"], "replay_success": replay["success"],
                "executions": result["executions_used"], "native_steps": result["native_steps_used"],
                "conversation_count": len(conversations), "roles": dict(Counter(m["from"] for m in conversations)),
                "tool_calls": dict(tool_counts), "tool_responses": len(seen_outputs),
                "image_count": len(images), "unique_image_count": len(image_data),
                "reasoning_records": reasoning_count, "encrypted_reasoning_records": encrypted_count,
                "thinking_policy": "Empty <think> blocks, as in the template; no decrypted or synthetic reasoning.",
                "system_policy": "Original base/developer instructions; effort and schemas for used tools in template notation. Tool schemas come from the format template, not a recovered raw API request.",
                "conversation_policy": "Original user/assistant text, tool arguments and outputs in source order; merge adjacent assistant items and adjacent tool responses only. No source commands executed.",
                "image_policy": "Decode the exact PNG bytes in agent tool responses; no resizing, descriptions, unviewed frames or replay images added. images order follows <image> order. Original /workspace paths inside commands are retained.",
                "low_level_actions_policy": "The requested format is the agent/tool conversation, not a replacement for the separate 1038-step replay trace; submission commands and their feedback are retained.",
                "source_collection": collection, "event_map": event_map, "image_map": image_map}
    manifest_path = output.with_suffix(".manifest.json")
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for path, raw in image_data.items():
        write_new(path, raw)
    write_new(output, encoded)
    write_new(manifest_path, manifest_bytes)
    # Reopen the deliverable and assets to validate actual on-disk data.
    if read_json(output) != training:
        raise ValueError("Written training JSON does not match the conversion")
    for item in image_map:
        if sha256(Path(item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("Written image hash mismatch")
    return {"output": str(output), "manifest": str(manifest_path),
            "messages": len(conversations), "roles": manifest["roles"],
            "tool_calls": dict(tool_counts), "tool_responses": len(seen_outputs),
            "images": len(images), "unique_images": len(image_data),
            "image_matches_source_png": sum(i["matches_source_png"] for i in image_map),
            "thinking": manifest["thinking_policy"], "bytes": len(encoded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.episode, args.template, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
