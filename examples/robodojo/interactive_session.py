from examples.robodojo.paths import run_dir
import hashlib
import json
import os
import re
import socket
import time

from orchestrator.session import Session
from orchestrator.session_client import receive, send
from simulators.isolated_program import IsolatedProgram
from simulators.robodojo import RoboDojoTask


from examples.robodojo.public_history import capture
from examples.robodojo.episode_workspace import LIMITS
from examples.robodojo.episode_health import PolicyActivity, atomic_json, identity
import orchestrator.session as session_module

session_module.capture_writable_changes = capture
root = run_dir()
name = os.environ["RL_EPISODE"]
assert re.fullmatch(r"e[0-9]{6}", name)
episode = root / name
render_receipt = episode / "render-receipt.json"
os.environ["EMBODIEDEVO_USD_CAMERA_RECEIPT"] = str(render_receipt)
row = json.loads((episode / "layout.json").read_text())
os.umask(0o022)
address = str(episode / "session.sock")
if len(os.fsencode(address)) >= 108:
    raise ValueError("Socket address too long")
assert os.environ.get("EMBODIEDEVO_NUMERIC_PEER")
env = RoboDojoTask(row["env_task"], seed=row["seed"])
try:
    assert hashlib.sha256(env.layout_path.read_bytes()).hexdigest() == row["layout_sha256"]
    assert env.x5_effective_travel and env.native_step_limit == LIMITS[row["task"]]
    env.program_executor = IsolatedProgram(env, memory_mb=8192)
    env.program_executor.start()
    session = Session(env, episode, phase="test", seed=row["seed"], budget=100, seconds=None, execution_seconds=1200)
    render = json.loads(render_receipt.read_bytes())
    if render.get("update_to_usd") is not True or (render.get("task"), render.get("seed"), render.get("pid")) != (row["env_task"], row["seed"], os.getpid()):
        raise RuntimeError("Cannot start rollout: invalid native wrist-camera writeback receipt")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(address)
        os.chmod(address, 0o666)
        listener.listen(1)
        listener.settimeout(2)
        initial = episode / "workspace/observations/000000"
        evidence = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(initial.glob("current_*.png"))}
        evidence["state"] = hashlib.sha256(initial.joinpath("arrays.npz").read_bytes()).hexdigest()
        atomic_json(episode / "ready.json", {"goal_sha256": hashlib.sha256(env.task_prompt().encode()).hexdigest(), "initial": evidence, "ready": True, "simulator_pid": os.getpid(), "simulator_start_ticks": identity(os.getpid())})
        last_request = time.monotonic()
        activity = PolicyActivity(episode, last_request)
        while not session.closed:
            if activity.idle(time.monotonic(), last_request):
                atomic_json(episode / "native-infrastructure.json", {"reason": "idle_no_rpc_or_policy_progress", "time": time.time()})
                raise TimeoutError("Idle rollout infrastructure, discard this trajectory")
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn, conn.makefile("rwb") as stream:
                conn.settimeout(15)
                req = receive(stream)
                try:
                    if req.get("op") not in {"instruction", "status", "finish", "observe", "exec"}:
                        raise ValueError("Invalid workspace protocol operation")
                    response = session.handle(req)
                    session.record_rpc(req, response)
                    if not session.closed and (env.terminated or env.truncated or env.success or session.used >= session.budget):
                        session.closed = True
                        session.reason = "native_terminal" if session.used < session.budget else "execution_budget"
                        session.save()
                    if session.closed:
                        temporary = episode / "terminal.tmp"
                        temporary.write_text(json.dumps({"monotonic_ns": time.monotonic_ns(), "native_success": bool(env.native.end_flag[0] and env.native.success[0]), "reason": session.reason}))
                        temporary.replace(episode / "terminal.json")
                except (PermissionError, ValueError) as exc:
                    if not session.valid:
                        print("Invalid simulator session:", type(exc).__name__, str(exc), flush=True)
                        response = {"ok": False, "error": "Session infrastructure failed; episode excluded"}
                    else:
                        response = {"ok": False, "error": str(exc)}
                send(stream, response)
                last_request = time.monotonic()
    atomic_json(episode / "host-final.json", {"valid": session.valid, "native_ended": bool(env.native.end_flag[0]), "native_success": bool(env.native.success[0]), "public_success": bool(env.success), "reason": session.reason})
finally:
    if getattr(env, "program_executor", None):
        env.program_executor.close()
    env.close()
