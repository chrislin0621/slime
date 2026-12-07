import json
import time
from pathlib import Path


def atomic_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


def identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] in ("Z", "X") else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


class PolicyActivity:
    def __init__(self, episode, now):
        self.trace = episode / "turns.jsonl"
        self.previous = None
        self.last = now

    def idle(self, now, last_rpc, limit=1200):
        try:
            info = self.trace.stat()
            current = (info.st_size, info.st_mtime_ns)
        except FileNotFoundError:
            current = None
        if current != self.previous:
            self.last = now
            self.previous = current
        return now - max(self.last, last_rpc) > limit


def check_native(episode, ready):
    if (episode / "terminal.json").exists() or (episode / "host-final.json").exists():
        return
    if "simulator_pid" not in ready:
        return
    if not ready["simulator_start_ticks"] or identity(ready["simulator_pid"]) != ready["simulator_start_ticks"]:
        if (episode / "terminal.json").exists() or (episode / "host-final.json").exists():
            return
        atomic_json(episode / "collector-infrastructure.json", {"reason": "native_process_lost", "time": time.time(), "pid": ready["simulator_pid"]})
        raise RuntimeError("Native simulator exited without a terminal outcome; discard this attempt")


def unstable_before_policy(episode):
    if any((episode / name).exists() for name in ("ready.json", "turns.jsonl", "terminal.json", "host-final.json", "sample.json")):
        return False
    log = episode / "native.log"
    if not log.is_file():
        return False
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 8192))
        tail = handle.read().rstrip().splitlines()
    return bool(tail) and tail[-1] == b"Unstable envs: [0]" and b"[INFO] Resetting all environments" in tail


RECOVERABLE = {"pending_shell_timeout", "reset_gpu_headroom", "native_process_lost", "idle_no_rpc_or_policy_progress", "unstable_reset"}


def infrastructure_reason(episode):
    if (episode / "sample.json").exists():
        return None
    settlement = episode / "boundary-settlement.json"
    if settlement.is_file():
        record = json.loads(settlement.read_bytes())
        if record.get("status") == "pending_shell_timeout" and record.get("boundary") in ("context_limit", "policy_turn_limit", "no_tool", "native_or_finished") and record.get("turns", 0) > 0 and record.get("pending_after"):
            return "pending_shell_timeout"
    if (episode / "host-final.json").exists():
        return None
    admission = episode / "gpu-admission.json"
    if admission.is_file() and not any((episode / name).exists() for name in ("ready.json", "turns.jsonl", "serving-route.json", "terminal.json")):
        record = json.loads(admission.read_bytes())
        if record.get("reason") == "reset_gpu_headroom" and record.get("status") == "expired" and record.get("waited_seconds", 0) >= 120:
            return "reset_gpu_headroom"
    for file, allowed in [("collector-infrastructure.json", {"native_process_lost"}), ("native-infrastructure.json", {"idle_no_rpc_or_policy_progress"})]:
        path = episode / file
        if path.is_file() and (reason := json.loads(path.read_bytes()).get("reason")) in allowed:
            return reason
    return "unstable_reset" if unstable_before_policy(episode) else None


def retryable_infrastructure(episode):
    return infrastructure_reason(episode) is not None
