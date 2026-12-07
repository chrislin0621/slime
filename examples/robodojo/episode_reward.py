from dataclasses import dataclass
from math import isfinite


EFFICIENCY_BUDGET = dict.fromkeys(("build_tower", "classify_objects", "deposit_coin", "pick_from_conveyor_by_image", "sweep_blocks"), 120)


@dataclass(frozen=True)
class HostOutcome:
    task: str
    valid: bool
    native_ended: bool
    native_success: bool
    public_success: bool
    committed_turns: int


def score_episode(outcome, *, efficiency=True):
    if type(outcome.valid) is not bool or not outcome.valid:
        raise ValueError("Infrastructure/unverified outcome: exclude, do not score as failure")
    fields = (outcome.native_ended, outcome.native_success, outcome.public_success)
    if not all(type(field) is bool for field in fields):
        raise TypeError("Native flags must be booleans")
    if type(outcome.committed_turns) is not int or outcome.committed_turns <= 0:
        raise ValueError("A scored trajectory must contain at least one policy decision")
    budget = EFFICIENCY_BUDGET[outcome.task]
    success = outcome.native_ended and outcome.native_success
    if success != outcome.public_success:
        raise ValueError("Native and public success disagree")
    return float(success) * (1.0 + (0.05 * max(0.0, 1.0 - outcome.committed_turns / budget) if efficiency else 0.0))


def validate_policy_turn(token_ids, logprobs):
    if not token_ids or len(token_ids) != len(logprobs):
        raise ValueError("Incomplete policy decision")
    if not all(type(token) is int and token >= 0 for token in token_ids):
        raise ValueError("Invalid policy token IDs")
    if not all(isinstance(value, (float, int)) and isfinite(value) and value <= 1e-5 for value in logprobs):
        raise ValueError("Invalid old policy log probabilities")
