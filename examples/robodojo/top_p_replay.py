import base64
import hashlib

import numpy as np


SAMPLING_P = 0.95
FILENAME = "policy-top-p.npz"


def request_support(params):
    if params["top_p"] != SAMPLING_P:
        raise ValueError("Unexpected rollout nucleus")
    params.setdefault("custom_params", {}).update(return_top_p_token_ids=True, return_top_p_log_probs=True)


def check(spans, support, tokens, mask):
    if spans.dtype != np.dtype("<i4") or support.dtype != np.dtype("<i4") or spans.ndim != 1 or support.ndim != 1:
        raise ValueError("Invalid top-p replay arrays")
    if len(spans) != len(tokens) + 1 or len(mask) != len(tokens) or spans[0] != 0 or spans[-1] != len(support):
        raise ValueError("Top-p offsets do not cover the response")
    widths = np.diff(spans.astype(np.int64))
    mask = np.asarray(mask)
    if np.any(widths < 0) or not np.array_equal(widths > 0, mask) or np.any(support < 0):
        raise ValueError("Top-p spans must exist exactly for policy tokens")
    for start in range(0, len(tokens), 2048):
        end = min(len(tokens), start + 2048)
        active = np.flatnonzero(widths[start:end]) + start
        if len(active):
            matches = support[spans[start] : spans[end]] == np.repeat(np.asarray(tokens[start:end]), widths[start:end])
            if not np.all(np.logical_or.reduceat(matches, spans[active] - spans[start])):
                raise ValueError("Sampled policy token missing from its own top-p nucleus")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Replay:
    def __init__(self):
        self.ids = []
        self.ends = [np.zeros(1, dtype="<i4")]
        self.count = 0

    def policy(self, meta, tokens, sampled_logp):
        arrays = []
        for name in ("top_p_token_offsets", "top_p_token_ids"):
            if not isinstance(meta.get(name), str):
                raise ValueError("Missing SGLang replay field: " + name)
            arrays.append(np.frombuffer(base64.b64decode(meta[name], validate=True), dtype="<i4"))
        spans, support = arrays
        check(spans, support, tokens, np.ones(len(tokens), dtype=bool))
        if not isinstance(meta.get("top_p_log_probs"), str):
            raise ValueError("Missing SGLang replay field: top_p_log_probs")
        scores = np.frombuffer(base64.b64decode(meta["top_p_log_probs"], validate=True), dtype="<f4")
        if scores.shape != support.shape or len(sampled_logp) != len(tokens):
            raise ValueError("Top-p probability count mismatch")
        target = support == np.repeat(tokens, np.diff(spans))
        if int(target.sum()) != len(tokens) or not np.allclose(scores[target], sampled_logp, rtol=1e-5, atol=1e-6):
            raise ValueError("Top-p log probabilities do not match sampled tokens")
        if self.count + len(support) > np.iinfo(np.int32).max:
            raise ValueError("Top-p offsets exceed Slime int32 range")
        self.ends.append(spans[1:] + self.count)
        self.ids.append(support)
        self.count += len(support)
        return len(support)

    def observation(self, count):
        self.ends.append(np.full(count, self.count, dtype="<i4"))

    def save(self, episode, tokens, mask):
        offsets, ids = np.concatenate(self.ends), np.concatenate(self.ids)
        check(offsets, ids, tokens, mask)
        target = episode / FILENAME
        with target.open("xb") as stream:
            np.savez(stream, offsets=offsets, ids=ids)
        return {"sha256": file_digest(target), "top_p": SAMPLING_P, "candidates": len(ids)}


def load(episode, record, top_p, tokens, mask):
    if not isinstance(record, dict) or record.get("top_p") != top_p or top_p != SAMPLING_P:
        raise ValueError("No attested top-p replay for this sampling policy")
    target = episode / FILENAME
    if file_digest(target) != record["sha256"]:
        raise ValueError("Top-p replay digest mismatch")
    with np.load(target, allow_pickle=False) as arrays:
        offsets, ids = arrays["offsets"], arrays["ids"]
    check(offsets, ids, tokens, mask)
    if len(ids) != record["candidates"]:
        raise ValueError("Top-p candidate count mismatch")
    return ids, offsets
