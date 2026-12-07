"""Launch one fresh eight-GPU run; never reclaim devices or restart an old run."""

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .online_protocol import digest, validate
from .paths import HERE, run_dir
from .prepare import file_hash, read


def allocation(root):
    manifest = read(root / "prepared.json")
    if manifest["model"] != os.environ["RD_MODEL"] or manifest["train_sha256"] != file_hash(root / "native-train/train.jsonl") or manifest["prefix_file_sha256"] != file_hash(root / "first-turn.json") or manifest["protocol_sha256"] != digest(validate(read(root / "step372-calibration/training-protocol.json"))):
        raise ValueError("Model, protocol or prepared data changed; use a new RD_RUN")
    image = Path(os.environ["RD_IMAGE_ROOT"])
    native = Path(os.environ["RD_NATIVE_TASKS"])
    if not ((image / "root/Megatron-LM/megatron/core/__init__.py").is_file() and (native / "tasks").is_dir() and (native / "config").is_dir() and os.access(os.environ["RD_COLLECT_PYTHON"], os.X_OK)):
        raise ValueError("Missing local Slime image, pinned native tasks or collector interpreter")

    def smi(query):
        return subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=15).strip()

    if smi("--query-compute-apps=pid"):
        raise RuntimeError("GPUs occupied: refusing to start or stop another job")
    inventory = smi("--query-gpu=index,uuid,pci.bus_id").splitlines()
    if [int(line.split(",")[0]) for line in inventory] != list(range(8)):
        raise RuntimeError("Expected eight exclusively allocated local GPUs")
    return inventory


def stop_owned(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    root = run_dir()
    out = root / "native-train/eight-card"
    with ExitStack() as stack:
        lock = stack.enter_context((root / "run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inventory = allocation(root)
        with (out / "allocation.json").open("x") as stream:
            json.dump({"hostname": socket.gethostname(), "time": time.time(), "inventory": inventory}, stream)
        (root / "native-train/device-inventory.csv").write_text("\n".join(inventory) + "\n")

        def launch(command, filename):
            log = stack.enter_context((out / filename).open("x"))
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stack.callback(stop_owned, process)
            return process

        def ready(process, marker, is_ready):
            deadline = time.monotonic() + 30
            while not is_ready(marker):
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Component failed before publishing {marker.name}; see {out}")
                time.sleep(0.25)

        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        anchor = launch(["bash", HERE / "net_anchor.sh"], "network.log")
        ready(anchor, root / "private-network.hosts", Path.is_file)
        broker = launch([sys.executable, "-B", "-m", "examples.robodojo.episode_broker", "http://127.0.0.1:21851/generate"], "broker.log")
        ready(broker, root / "broker.sock", Path.is_socket)
        job = launch(["bash", HERE / "in_private_net.sh", "bash", HERE / "in_slime_image.sh", "bash", HERE / "launch_native.sh", "train"], "train.log")
        while job.poll() is None:
            if anchor.poll() is not None or broker.poll() is not None:
                raise RuntimeError("Episode broker or private network exited during training")
            time.sleep(2)
        return job.returncode


if __name__ == "__main__":
    sys.exit(main())
