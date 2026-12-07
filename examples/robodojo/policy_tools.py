import base64
import hashlib
import os
import re
import selectors
import subprocess
import time
from pathlib import PurePosixPath

from examples.robodojo.episode_workspace import workspace_command


class PendingShellTimeout(TimeoutError):
    pass


def close_input(proc):
    try:
        proc.stdin.close()
    except BrokenPipeError:
        pass


class PolicyTools:
    def __init__(self, episode, memory, tokenizer):
        self.episode = episode
        self.workspace = episode / "workspace"
        self.memory = memory
        self.tokenizer = tokenizer
        self.jobs = {}
        self.sequence = 0

    def close(self):
        for proc, _ in self.jobs.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=15)
            proc.stdout.close()
            close_input(proc)

    def settle_at_boundary(self, terminal, max_wait=1250):
        if not self.jobs or terminal():
            return
        beginning = time.monotonic()
        deadline = beginning + max_wait
        with selectors.DefaultSelector() as selector:
            for session, (proc, _) in self.jobs.items():
                close_input(proc)
                selector.register(proc.stdout, selectors.EVENT_READ, session)
            while self.jobs and not terminal():
                live_deadlines = []
                for session, (proc, started) in list(self.jobs.items()):
                    running = proc.poll() is None
                    if not running and proc.stdout.fileno() not in selector.get_map():
                        proc.stdout.close()
                        self.jobs.pop(session)
                    elif running:
                        live_deadlines.append(max(beginning + min(5, max_wait), started + max_wait))
                if not self.jobs:
                    return
                left = min([deadline, *live_deadlines]) - time.monotonic()
                if left <= 0:
                    if terminal():
                        return
                    raise PendingShellTimeout(f"Unsettled shell sessions: {sorted(self.jobs)}")
                for key, _ in selector.select(min(0.2, left)):
                    if not os.read(key.fileobj.fileno(), 65536):
                        selector.unregister(key.fileobj)

    def execute(self, kind, args, seen):
        if kind == "view_image":
            path = re.fullmatch(r"(?:/workspace/)?(observations/[0-9]{6}/current_cam_[a-zA-Z0-9_]+\.png)", args.get("path", ""))
            if not path or len(seen) >= 2:
                raise ValueError("Use up to two current camera PNGs under observations/ per decision")
            frame = self.workspace / path[1]
            if not frame.is_file():
                raise ValueError("Current camera frame not found")
            data = frame.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 5 * 1024**2:
                raise ValueError("Invalid camera PNG")
            seen.append((path[1], base64.b64encode(data).decode()))
            return "<|vision_start|><|image_pad|><|vision_end|>"
        cap = max(64, min(int(args.get("max_output_tokens", 6000)), 10000))
        wait = max(0.01, min(int(args.get("yield_time_ms", 10000 if kind == "exec_command" else 1000)) / 1000, 60))
        if kind == "exec_command":
            command = args.get("cmd", "")
            if not command or len(command) > 32000 or len(self.jobs) >= 12:
                raise ValueError("Invalid command or too many outstanding sessions")
            cwd = PurePosixPath("/workspace") / args.get("workdir", "/workspace")
            if not cwd.is_relative_to("/workspace") or ".." in cwd.parts:
                raise ValueError("Working directory must be within /workspace")
            if args.get("tty", "false").lower() == "true":
                raise ValueError("Interactive TTY is unavailable; use a non-TTY shell session")
            wrapper = workspace_command(self.workspace, self.memory, session_socket=self.episode / "session.sock")
            proc = subprocess.Popen(wrapper + ["/bin/bash", "--noprofile", "--norc", "-c", 'umask 022; cd -- "$1" && eval -- "$2"', "episode", str(cwd), command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, close_fds=True)
            self.sequence += 1
            session = self.sequence
            self.jobs[session] = (proc, time.monotonic())
        elif kind == "write_stdin":
            session = int(args.get("session_id", "-1"))
            if session not in self.jobs:
                raise ValueError("Unknown or completed session ID")
            proc, _ = self.jobs[session]
            chars = args.get("chars", "")
            if chars and len(chars) <= 4096:
                try:
                    proc.stdin.write(chars.encode())
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
        else:
            raise ValueError("Unknown tool")
        proc, start = self.jobs[session]
        chunk = bytearray()
        end = time.monotonic() + wait
        if time.monotonic() - start > 1250:
            proc.kill()
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while time.monotonic() < end and len(chunk) < 512 * 1024:
                if not selector.select(max(0, end - time.monotonic())):
                    break
                part = os.read(proc.stdout.fileno(), 65536)
                if not part:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    break
                chunk.extend(part)
        running = proc.poll() is None
        if not running:
            extra = proc.stdout.read(512 * 1024) or b""
            chunk.extend(extra)
            self.jobs.pop(session)
            proc.stdout.close()
            close_input(proc)
        text = chunk.decode(errors="replace")
        output_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(output_ids) > cap:
            text = self.tokenizer.decode(output_ids[: cap // 2], skip_special_tokens=False) + "\n[tool output truncated]\n" + self.tokenizer.decode(output_ids[-cap // 2 :], skip_special_tokens=False)
        state = f"Process running with session ID {session}" if running else f"Process exited with code {proc.returncode}"
        return f"Chunk ID: {hashlib.sha256(chunk).hexdigest()[:6]}\n{state}\nOriginal token count: {len(output_ids)}\nOutput:\n{text}"


def decode_calls(text):
    tail = text.rsplit("</think>", 1)[-1]
    calls = re.findall(r"<tool_call>\s*<function=([\w.]+)>(.*?)</function>\s*</tool_call>", tail, re.S)
    return [(kind.removeprefix("functions."), dict(re.findall(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", body, re.S))) for kind, body in calls]
