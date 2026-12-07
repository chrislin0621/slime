from examples.robodojo.paths import run_dir
import argparse
import collections
import csv
import functools
import json
import statistics
import time

root = run_dir()
out = root / "v1"
from examples.robodojo.episode_reward import HostOutcome
from examples.robodojo.online_protocol import digest, score, validate

columns = ("phase", "group", "policy_version", "task", "n", "success_rate", "mean_reward", "mean_efficiency_bonus", "mean_turns", "turn_limit_rate", "context_limit_rate", "mixed_success_failure")


def load(path):
    return json.loads(path.read_bytes())


@functools.cache
def verified(path, expected_digest):
    row = load(path)
    if row.get("protocol_sha256") != expected_digest:
        return None
    if row["receipt"] != path.parent.name:
        raise ValueError("Bad training receipt")
    episode = root / row["episode"]
    host = load(episode / "host-final.json")
    layout = load(episode / "layout.json")
    if row["layout"] != layout["layout_sha256"] or len(row["versions"]) != 1:
        raise ValueError("Mismatched layout or version")
    if "turns" not in row:
        sample = load(episode / "sample.json")
        row.update(turns=sample["turns"], boundary=sample["boundary"])
    outcome = HostOutcome(layout["task"], host["valid"], host["native_ended"], host["native_success"], host["public_success"], row["turns"])
    protocol = validate(load(out / "requested-protocol.json"))
    if row["reward"] != score(outcome, protocol) or not 0 < row["turns"] <= protocol["max_policy_turns"]:
        raise ValueError("Inconsistent verified training reward")
    return {**row, "task": layout["task"], "success": int(host["public_success"])}


def groups(rows):
    by_group = collections.defaultdict(list)
    for row in rows:
        by_group[(row["phase"], row["group"])].append(row)
    points = []
    for (phase, group), records in sorted(by_group.items()):
        if len(records) < 8:
            continue
        if len(records) != 8 or len({row["index"] for row in records}) != 8 or len({row["episode"] for row in records}) != 8 or len({(row["layout"], tuple(row["versions"])) for row in records}) != 1:
            raise ValueError("Mixed or duplicated samples in a group")
        success = statistics.mean(row["success"] for row in records)
        reward = statistics.mean(row["reward"] for row in records)
        points.append(
            dict(
                zip(
                    columns,
                    (
                        phase,
                        group,
                        records[0]["versions"][0],
                        records[0]["task"],
                        8,
                        success,
                        reward,
                        reward - success,
                        statistics.mean(row["turns"] for row in records),
                        statistics.mean(row["boundary"] == "policy_turn_limit" for row in records),
                        statistics.mean(row["boundary"] == "context_limit" for row in records),
                        int(0 < success < 1),
                    ),
                    strict=True,
                )
            )
        )
    return points


def write(points):
    temp = out / "reward_curve.csv.tmp"
    with temp.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(points)
    temp.replace(out / "reward_curve.csv")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    fig, axes = pyplot.subplots(2, 1, figsize=(8, 6), sharex=True)
    for axis, phase in zip(axes, ("two-card", "eight-card"), strict=True):
        subset = sorted((row for row in points if row["phase"] == phase), key=lambda row: row["group"])
        axis.set_title(phase)
        axis.set_ylim(-0.04, 1.09)
        axis.grid(alpha=0.2)
        if subset:
            for column, marker in [("mean_reward", "o"), ("success_rate", "x"), ("turn_limit_rate", ".")]:
                axis.plot([row["group"] for row in subset], [row[column] for row in subset], marker=marker, label=column)
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "Waiting for a complete group (no data yet)", transform=axis.transAxes, ha="center")
    axes[-1].set_xlabel("Native Slime layout group (8 verified rollouts; not optimizer step)")
    fig.tight_layout()
    temp = out / "reward_curve.tmp.png"
    fig.savefig(temp, dpi=120)
    pyplot.close(fig)
    temp.replace(out / "reward_curve.png")


def main(watch):
    expected = digest(validate(load(out / "requested-protocol.json")))
    previous = None
    while True:
        rows = [row for path in (root / "receipts").glob("*/slime.json") if (row := verified(path, expected)) is not None]
        points = groups(rows)
        if previous != points:
            write(points)
            previous = points
        if not watch or (root / "native-train/eight-card/finished.json").exists():
            break
        if not (root / "native-train/eight-card/direct-request.json").exists() and (root / "native-train/two-card/finished.json").exists() and not (root / "native-train/two-card/green.json").exists() and load(root / "native-train/two-card/finished.json")["exit_code"] != 0:
            break
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    main(parser.parse_args().watch)
