from examples.robodojo.paths import run_dir
import json
import time

from examples.robodojo.episode_health import RECOVERABLE, atomic_json


FILTER = "examples.robodojo.rollout_validity.keep_verified_group"
SOURCE = "examples.robodojo.refill_source.SameLayoutSource"


def excluded_sample(args, sample, result, request, root):
    receipt = request["request_id"]
    directory = root / "receipts" / receipt
    if (
        getattr(args, "dynamic_sampling_filter_path", None) != FILTER
        or getattr(args, "data_source_path", None) != SOURCE
        or args.group_rm
        or args.partial_rollout
        or result.get("disposition") != "exclude_group"
        or result.get("reason") not in RECOVERABLE
        or any(result.get(key) != value for key, value in request.items())
        or result != json.loads((directory / "excluded.json").read_bytes())
        or (directory / "slime.json").exists()
        or (root / result["episode"] / "sample.json").exists()
    ):
        raise ValueError("Unverified exclusion or no mandatory group filter; refuse training")
    sample.status = sample.Status.ABORTED
    sample.response = ""
    sample.metadata = {**sample.metadata, "rd_excluded": result["reason"], "rd_receipt": receipt}
    return sample


def keep_verified_group(args, group, **kwargs):
    from slime.rollout.filter_hub.base_types import DynamicFilterOutput

    if len(group) != args.n_samples_per_prompt or len({item.group_index for item in group}) != 1 or len({item.index for item in group}) != len(group) or len({item.metadata["rd_layout_sha256"] for item in group}) != 1:
        raise ValueError("Malformed native layout group")
    excluded = [item for item in group if "rd_excluded" in item.metadata]
    verified = [item for item in group if "rd_excluded" not in item.metadata]
    if any(item.status not in (item.Status.COMPLETED, item.Status.TRUNCATED) or item.reward is None or not item.metadata.get("rd_receipt") or len(item.weight_versions) != 1 for item in verified) or len({tuple(item.weight_versions) for item in verified}) > 1:
        raise ValueError("Unverified sample or mixed policy in native layout group")
    if not excluded:
        args._rd_rejected_groups = 0
        return DynamicFilterOutput(keep=True)
    for item in excluded:
        if item.status != item.Status.ABORTED or item.reward is not None or item.metadata["rd_excluded"] not in RECOVERABLE:
            raise ValueError("Invalid sample must never be assigned a reward")
        atomic_json(run_dir() / "receipts" / item.metadata["rd_receipt"] / "group-exclusion.json", dict(group=item.group_index, reason=item.metadata["rd_excluded"], indices=[member.index for member in group], time=time.time()))
    args._rd_rejected_groups = getattr(args, "_rd_rejected_groups", 0) + 1
    if args._rd_rejected_groups >= 4:
        raise RuntimeError("Four consecutive incomplete layout groups; stopping for systemic infrastructure failure")
    if not hasattr(args, "_rd_refill_layouts"):
        args._rd_refill_layouts = []
    args._rd_refill_layouts.append(group[0].metadata["rd_layout_sha256"])
    return DynamicFilterOutput(keep=False, reason="robodojo_unverified_infrastructure", keep_when_insufficient=False)
