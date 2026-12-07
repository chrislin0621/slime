from examples.robodojo.paths import run_dir
import hashlib
import json
import os
import sys
import time
from pathlib import Path

root = run_dir()
phase = os.environ.get("RD_PHASE", "two-card")
if phase not in ("two-card", "eight-card") or len(sys.argv) < 2:
    raise ValueError("Invalid training resource wrapper arguments")
base = Path("/sys/fs/cgroup/memory")
group = base / ("slime-robodojo-" + hashlib.sha256(os.fsencode(root)).hexdigest()[:16])
if "/kubepods/" not in next(line for line in Path("/proc/self/cgroup").read_text().splitlines() if ":memory:" in line):
    raise RuntimeError("Expected the private training container cgroup")
group.mkdir(exist_ok=True)
if (group / "cgroup.procs").read_text().strip():
    raise RuntimeError("Another job is still in the training cgroup")


def number(path):
    return int(path.read_text())


stats = {key: int(value) for key, value in (line.split() for line in (base / "memory.stat").read_text().splitlines())}
unit = 1024**3
limit = number(base / "memory.limit_in_bytes")
current = number(base / "memory.usage_in_bytes")
reclaim = stats["total_active_file"] + stats["total_inactive_file"]
reserve = 56 * unit if phase == "two-card" else 128 * unit
allowance = min(720 * unit, limit - current + reclaim - reserve)
allowance = allowance // unit * unit
if allowance < 220 * unit:
    raise RuntimeError("Insufficient private host memory; did not start training")
(group / "memory.limit_in_bytes").write_text(str(allowance))
record = {"phase": phase, "time": time.time(), "parent_cap_gib": limit // unit, "available_including_file_cache_gib": (limit - current + reclaim) // unit, "reserved_for_other_jobs_gib": reserve // unit, "private_cap_gib": number(group / "memory.limit_in_bytes") // unit, "cgroup": str(group)}
directory = root / "native-train" / phase
directory.mkdir(exist_ok=True)
(directory / "host-memory.json").write_text(json.dumps(record))
(group / "cgroup.procs").write_text(str(os.getpid()))
print("Private training memory boundary:", record, flush=True)
os.execvp(sys.argv[1], sys.argv[1:])
