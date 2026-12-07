from examples.robodojo.paths import HERE, run_dir
import os
import subprocess
import sys
import time
from pathlib import Path

from examples.robodojo.episode_health import atomic_json, identity


MIN_FREE_MIB = 32768
WAIT_SECONDS = 120


def snapshot(root, card, permitted):
    def smi(query):
        return subprocess.check_output(["nvidia-smi", "-i", str(card), query, "--format=csv,noheader,nounits"], text=True, timeout=10)

    for pid in smi("--query-compute-apps=pid").split():
        if pid in permitted and identity(pid) == permitted[pid]:
            continue
        process = Path("/proc") / pid
        try:
            allowed = os.fsencode(HERE / "interactive_session.py") in (process / "cmdline").read_bytes().split(b"\0") or os.path.samefile(process / "root", os.environ["RD_IMAGE_ROOT"])
        except (FileNotFoundError, ProcessLookupError):
            if process.exists():
                raise
            continue
        if not allowed:
            raise RuntimeError(f"GPU {card} has unrelated compute process {pid}; refusing reset")
    return int(smi("--query-gpu=memory.free"))


def admit(episode, card, measure, timeout, clock=time.monotonic, sleep=time.sleep):
    started = clock()
    while True:
        free = measure()
        elapsed = clock() - started
        status = "admitted" if free > MIN_FREE_MIB else "expired" if elapsed >= timeout else "waiting"
        record = dict(reason="reset_gpu_headroom", status=status, card=card, free_mib=free, required_exclusive_mib=MIN_FREE_MIB, waited_seconds=round(elapsed, 2), epoch=time.time())
        atomic_json(episode / "gpu-admission.json", record)
        if status == "admitted":
            return
        if status == "expired":
            raise TimeoutError(f"GPU {card} free {free} MiB, need >{MIN_FREE_MIB} MiB before reset")
        sleep(min(5, timeout - elapsed))


if __name__ == "__main__":
    import json

    root = run_dir()
    card = int(sys.argv[1])
    phase = os.environ.get("RD_PHASE", "two-card")
    permitted = {}
    if phase == "two-card":
        lease = json.loads((root / f"lease-{card}.json").read_bytes())
        if card not in (6, 7) or lease["index"] != card:
            raise ValueError("Unexpected two-card simulator GPU")
        permitted[str(lease["pid"])] = str(lease["start"])
    elif phase != "eight-card" or not 0 <= card < 8:
        raise ValueError("Unexpected simulator GPU allocation")
    admit(root / os.environ["RL_EPISODE"], card, lambda: snapshot(root, card, permitted), WAIT_SECONDS if phase == "eight-card" else 0)
