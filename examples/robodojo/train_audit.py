import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as distributed


def before_train_step(args, rollout_id, step_id, model, optimizer, scheduler):
    rank = distributed.get_rank()
    directory = Path(os.environ["RD_RUN"]) / "native-train" / os.environ.get("RD_PHASE", "two-card")
    tensors = []
    for chunk_index, chunk in enumerate(model):
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad or not parameter.is_contiguous() or parameter.ndim < 2:
                continue
            if parameter.numel() < 1024:
                continue
            tensors.append((f"{chunk_index}.{name}", parameter))
    chosen = tensors[:: max(1, len(tensors) // 48)]
    if not chosen:
        raise RuntimeError("No trainable parameters for pre/post update verification")

    def sample_parameters():
        with torch.no_grad():
            return torch.cat([parameter.detach().view(-1)[:: max(1, parameter.numel() // 2048)][:2048].float() for _, parameter in chosen]).cpu()

    original = optimizer.step
    before = sample_parameters()

    def audited_step(*positions, **keywords):
        try:
            result = original(*positions, **keywords)
            successful, norm, zeros = result
            delta = (sample_parameters() - before).abs()
            record = {
                "time": time.time(),
                "rank": rank,
                "rollout_id": int(rollout_id),
                "step_id": int(step_id),
                "update_successful": bool(successful),
                "grad_norm": float(norm) if norm is not None else None,
                "sampled": delta.numel(),
                "num_changed": int(torch.count_nonzero(delta)),
                "max_delta": float(delta.max()),
                "names": [name for name, _ in chosen],
            }
            target = directory / f"update-{int(rollout_id):03d}-{int(step_id):03d}-rank{rank}.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(record))
            temp.replace(target)
            return result
        finally:
            optimizer.step = original

    optimizer.step = audited_step
