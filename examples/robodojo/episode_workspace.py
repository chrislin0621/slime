import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from examples.robodojo.check_episode_inputs import BUNDLE, MEMORY, load, render_instruction, sha


LIMITS = {"build_tower": 1050, "classify_objects": 1100, "deposit_coin": 300, "pick_from_conveyor_by_image": 700, "sweep_blocks": 1000}
from examples.robodojo.paths import EVO

BWRAP = EVO / "configs/dual-backend.local.d/bwrap"


def stage_memory(destination):
    spec = load(BUNDLE / "reproduction-spec.json")
    manifest = {**spec["memory_body_sha256"], **spec["oss_index_sha256"]}
    assert len(manifest) == 787
    destination.mkdir(mode=0o700)
    for relative, digest in manifest.items():
        path = Path(relative)
        assert path.parts[0] in {"skills", "lessons"} and ".." not in path.parts
        body = (MEMORY / path).read_bytes()
        if sha(body) != digest:
            raise ValueError(f"Frozen memory differs: {path}")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        target.chmod(0o444)
    for folder in sorted(destination.rglob("*")):
        if folder.is_dir():
            folder.chmod(0o555)
    destination.chmod(0o555)


def stage_episode(task, destination):
    if task not in LIMITS:
        raise ValueError("Unknown logical task")
    destination.mkdir(mode=0o755)
    for name in ("observations", "scripts", "primitives", "submission", "scratch", "skills", "lessons"):
        path = destination / name
        path.mkdir(mode=0o755)
        if name in {"submission", "scratch"}:
            identity = episode_uid(destination)
            os.chown(path, identity, 0)
            path.chmod(0o2750)
        else:
            path.chmod(0o755)
    (destination / "instruction.md").write_bytes(render_instruction(task, 100, LIMITS[task]))
    for name in ("scripts/env.py", "primitives/primitives.md"):
        shutil.copyfile(BUNDLE / "task_inputs" / task / name, destination / name)
    for path in destination.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    destination.chmod(0o755)


def episode_uid(workspace):
    return 200000000 + int(sha(os.fsencode(workspace.resolve()))[:7], 16)


def workspace_command(workspace, memory, *, session_socket=None):
    command = [
        str(BWRAP),
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "PATH",
        "/tools:/usr/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--dir",
        "/usr",
        "--ro-bind",
        "/usr/bin",
        "/usr/bin",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/bin",
        "/bin",
        "--ro-bind",
        "/usr/lib64",
        "/usr/lib64",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dir",
        "/tools",
        "--symlink",
        "/usr/bin/python3",
        "/tools/python",
        "--ro-bind",
        shutil.which("rg"),
        "/tools/rg",
        "--dir",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(workspace),
        "/workspace",
    ]
    for name in ("skills", "lessons"):
        command.extend(["--ro-bind", str(memory / name), "/workspace/" + name])
    for name in ("scratch", "submission"):
        command.extend(["--bind", str(workspace / name), "/workspace/" + name])
    packages = Path("/opt/conda/envs/ai/lib/python3.12/site-packages")
    for relative in ("/usr/local", "/usr/local/lib", "/usr/local/lib/python3.12", "/usr/local/lib/python3.12/dist-packages"):
        command.extend(["--perms", "0755", "--dir", relative])
    for name in ("numpy", "numpy.libs", "PIL", "pillow.libs"):
        command.extend(["--ro-bind", str(packages / name), "/usr/local/lib/python3.12/dist-packages/" + name])
    command.extend(["--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1"])
    if session_socket is not None:
        if not session_socket.is_socket():
            raise ValueError("Expected a live episode socket")
        command.extend(["--dir", "/run", "--ro-bind", str(session_socket), "/run/episode.sock", "--setenv", "EMBODIEDEVO_SOCKET", "/run/episode.sock"])
    identity = episode_uid(workspace)
    return command + [
        "--chdir",
        "/workspace",
        "--",
        "/usr/bin/setpriv",
        f"--reuid={identity}",
        f"--regid={identity}",
        "--clear-groups",
        "--no-new-privs",
        "--bounding-set=-all",
        "--inh-caps=-all",
        "--ambient-caps=-all",
        "/usr/bin/prlimit",
        "--as=2147483648",
        "--nproc=64",
        "--nofile=256",
        "--fsize=33554432",
        "--cpu=120",
        "--",
    ]


def read_only_probe(workspace, memory, scratch_test):
    if scratch_test not in {"first", "next"}:
        raise ValueError("Unknown probe")
    script = """set -eu; test "$(id -u)" -ge 200000000; test ! -e /mnt/workspace; test ! -e /dev/nvidiactl;
    python -c 'import numpy as np; from PIL import Image; assert np.asarray(Image.new("RGB",(2,2))).shape == (2,2,3)';
    test -r primitives/primitives.md && test -r scripts/env.py; rg -q 'skills/INDEX.md' instruction.md;
    rg -q -i 'grasp|transfer|coin' skills/INDEX.md; rg -q -i 'failure|grasp|coin' lessons/INDEX.md;
    test ! -e scratch/memory_selection.md; test ! -e submission/solution.py;
    if touch skills/.write-test 2>/dev/null || touch lessons/.write-test 2>/dev/null || touch instruction.md 2>/dev/null; then exit 4; fi;
    echo observed > scratch/memory_selection.md; echo pass > submission/solution.py"""
    subprocess.run(workspace_command(workspace, memory) + ["/bin/sh", "-c", script], check=True, timeout=20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=LIMITS, default="deposit_coin")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="linxiao-rl-input-") as folder:
        root = Path(folder)
        stage_memory(root / "frozen")
        for name in ("first", "next"):
            workspace = root / name
            stage_episode(args.task, workspace)
            read_only_probe(workspace, root / "frozen", name)
        print(
            json.dumps(
                {"task": args.task, "episodes": 2, "frozen_files": 787, "uid": episode_uid(workspace), "read_only_inputs": True, "cross_episode_scratch": False, "instruction_sha256": sha((workspace / "instruction.md").read_bytes()), "startup_sha256": sha((BUNDLE / "prompts/cli_startup_prompt.txt").read_bytes())}
            )
        )


if __name__ == "__main__":
    main()
