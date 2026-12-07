from examples.robodojo.paths import HERE, run_dir
import argparse
import fcntl
import itertools
import json
import os
import queue
import re
import socketserver
import subprocess
import threading
import time
from examples.robodojo.episode_health import atomic_json, infrastructure_reason


design = HERE / "splits"


class Broker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = False
    request_queue_size = 48

    def __init__(self, address, endpoints):
        root = run_dir()
        self.endpoints = set(endpoints)
        self.rows = {row["layout_sha256"]: row for row in map(json.loads, (design / "train.jsonl").read_text().splitlines())}
        self.full = os.environ.get("RD_PHASE", "two-card") == "eight-card"
        if self.full and not (root / "native-train/eight-card/allocation.json").is_file():
            raise RuntimeError("Eight-card ownership has not been granted")
        self.serial = itertools.count(100000 if self.full else 10000)
        self.guard = threading.Lock()
        self.slots = queue.Queue()
        for slot in range(8 if self.full else 4):
            self.slots.put(slot)
        super().__init__(address, Handler)
        os.chmod(address, 0o600)

    def sample(self, request):
        root = run_dir()
        if not isinstance(request, dict) or set(request) != {"layout", "endpoint", "request_id", "seed"}:
            raise ValueError("Invalid broker request")
        if request["layout"] not in self.rows or request["endpoint"] not in self.endpoints or not re.fullmatch(r"[0-9a-f]{32}", request["request_id"]):
            raise ValueError("Unknown train layout, endpoint or request ID")
        if type(request["seed"]) is not int or not 0 < request["seed"] < 2**30:
            raise ValueError("Invalid policy seed")
        with self.guard:
            receipt_dir = root / "receipts" / request["request_id"]
            receipt_dir.mkdir(mode=0o700)
            name = f"e{next(self.serial):06d}"
            while (root / name).exists():
                name = f"e{next(self.serial):06d}"
            (receipt_dir / "layout.json").write_text(json.dumps(self.rows[request["layout"]]))
            atomic_json(receipt_dir / "request.json", {**request, "episode": name, "time": time.time()})
        slot = self.slots.get()
        try:
            for attempt in (1, 2):
                log_path = receipt_dir / ("runner.log" if attempt == 1 else "runner-attempt-2.log")
                cores = f"{16 + slot * 16}-{25 + slot * 16}" if self.full else f"{24 + slot * 24}-{39 + slot * 24}"
                with log_path.open("x") as log:
                    result = subprocess.run(["taskset", "-c", cores, "bash", str(HERE / "run_one.sh"), name, str(request["seed"]), str(receipt_dir / "layout.json"), request["endpoint"]], env={**os.environ, "RL_PARALLEL_SLOT": str(slot), "RD_MANAGED_ROLLOUT": "1"}, stdout=log, stderr=subprocess.STDOUT, timeout=15000)
                valid = result.returncode == 0 and (root / name / "sample.json").is_file()
                reason = None if valid else infrastructure_reason(root / name)
                retry = reason is not None and attempt == 1
                with (receipt_dir / "attempts.jsonl").open("a") as ledger:
                    print(json.dumps({"episode": name, "attempt": attempt, "time": time.time(), "returncode": result.returncode, "sample_written": valid, "retry": retry, "infrastructure_reason": reason}), file=ledger)
                if valid:
                    return {"episode": name, "request_id": request["request_id"]}
                if reason and self.full and attempt == 2:
                    exclusion = {**request, "episode": name, "disposition": "exclude_group", "reason": reason}
                    atomic_json(receipt_dir / "excluded.json", exclusion)
                    return exclusion
                if not retry:
                    raise RuntimeError("Real episode did not produce verified training data: " + name)
                with self.guard:
                    previous = name
                    name = f"e{next(self.serial):06d}"
                    while (root / name).exists():
                        name = f"e{next(self.serial):06d}"
                    atomic_json(receipt_dir / "request.json", {**request, "episode": name, "time": time.time(), "superseded_infrastructure_attempt": previous})
        finally:
            self.slots.put(slot)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        try:
            packet = self.rfile.readline(4097)
            if len(packet) > 4096 or not packet.endswith(b"\n"):
                raise ValueError("Invalid broker request size")
            result = self.server.sample(json.loads(packet))
        except Exception as exc:
            result = {"error": str(exc)}
        try:
            self.wfile.write(json.dumps(result).encode() + b"\n")
        except BrokenPipeError:
            pass


if __name__ == "__main__":
    root = run_dir()
    parser = argparse.ArgumentParser()
    parser.add_argument("endpoint", nargs="+")
    args = parser.parse_args()
    os.umask(0o077)
    guard = (root / "broker.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    address = root / "broker.sock"
    address.unlink(missing_ok=True)
    (root / "receipts").mkdir(exist_ok=True, mode=0o700)
    with Broker(str(address), args.endpoint) as server:
        print("Ready", address, args.endpoint, flush=True)
        server.serve_forever()
