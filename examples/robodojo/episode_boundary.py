import time

from examples.robodojo.episode_health import atomic_json
from examples.robodojo.policy_tools import PendingShellTimeout


def finalize(episode, tools, boundary, turns, finish):
    def terminal_recorded():
        return (episode / "terminal.json").is_file() or (episode / "host-final.json").is_file()

    before = sorted(tools.jobs)
    requested = boundary
    started = time.monotonic()

    def record(status):
        atomic_json(episode / "boundary-settlement.json", dict(status=status, boundary=requested, resolved_boundary=boundary, turns=turns, pending_before=before, pending_after=sorted(tools.jobs), waited_seconds=round(time.monotonic() - started, 3), time=time.time()))

    try:
        tools.settle_at_boundary(terminal_recorded)
    except PendingShellTimeout:
        if not terminal_recorded():
            record("pending_shell_timeout")
            raise
    natural = terminal_recorded()
    if tools.jobs and not natural:
        raise RuntimeError("Boundary settlement returned with unaccounted jobs")
    evidence = finish(episode)
    if natural or evidence["public_success"] or evidence["reason"] in ("native_terminal", "execution_budget"):
        boundary = "native_or_finished"
    record("verified_terminal" if natural else "settled")
    return boundary, evidence
