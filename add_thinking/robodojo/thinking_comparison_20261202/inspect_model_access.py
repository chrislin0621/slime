#!/usr/bin/env python3
"""Probe exact corrected names on the same gateway; no key or raw reasoning saved."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import getpass
import json
from pathlib import Path
import urllib.error
import urllib.request

import compare_thinking as ct


def probe(url, key, body=None):
    headers = {"Authorization": "Bearer " + key}
    is_anthropic = url.endswith("/messages")
    route = "messages" if is_anthropic else "chat/completions"
    if is_anthropic:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    raw = None
    if body is not None:
        raw = ct.rt.json_bytes(body)
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=raw, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            value = json.load(response)
        if body is None:
            return {"endpoint": "models", "ok": True,
                    "model_ids": [v["id"] for v in value.get("data", []) if isinstance(v, dict) and "id" in v]}
        texts = []
        if is_anthropic:
            texts = [block["text"] for block in value.get("content", [])
                     if isinstance(block, dict) and block.get("type") == "text"]
        for choice in value.get("choices", []):
            content = choice.get("message", {}).get("content")
            if isinstance(content, str):
                texts.append(content)
        return ct.safe({"endpoint": route, "requested_model": body["model"],
                        "ok": bool(texts), "returned_model": value.get("model"),
                        "text": "\n".join(texts), "usage": value.get("usage")}, key)
    except urllib.error.HTTPError as exc:
        return {"endpoint": "models" if body is None else route,
                "requested_model": body.get("model") if body else None,
                "ok": False, "http_status": exc.code,
                "error": ct.safe(exc.read().decode(errors="replace")[:1800], key)}
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {"endpoint": "models" if body is None else route,
                "requested_model": body.get("model") if body else None,
                "ok": False, "error": ct.safe(str(exc), key)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["chat", "anthropic"], default="chat")
    args = parser.parse_args()
    key = getpass.getpass("API key (hidden, not saved): ")
    if not key:
        raise SystemExit("A user-provided API key is required")
    base = ct.endpoint(Path("/mnt/workspace/users/linxiao/.codex/config.toml")).removesuffix("/responses")
    names = [n.strip() for n in (ct.ROOT.parent.parent / "model_name.txt").read_text().splitlines() if n.strip()]
    claude = [n for n in names if n.startswith("cl-")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        existing_path = ct.ROOT / "model_access_diagnostics.json"
        existing = ct.rt.load_json(existing_path)["results"] if existing_path.is_file() else []
        futures = [] if existing else [pool.submit(probe, base + "/models", key)]
        route = "/messages" if args.protocol == "anthropic" else "/chat/completions"
        futures.extend(pool.submit(probe, base + route, key,
                                   {"model": model, "messages": [{"role": "user", "content": "Reply with OK only."}],
                                    "max_tokens": 128, "stream": False}) for model in claude)
        results = [future.result() for future in futures]
    output = {"purpose": "Exact-name access diagnostics, not a quality comparison.", "results": existing + results}
    ct.rt.checkpoint(ct.ROOT / "model_access_diagnostics.json", output)
    print(ct.rt.json_bytes({"new_probe_results": results}, pretty=True).decode(), end="")
