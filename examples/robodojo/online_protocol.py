import hashlib
import json
import math
import re

from examples.robodojo.episode_reward import EFFICIENCY_BUDGET, score_episode


SCHEMA = "step372-horizon-v1"


def validate(config):
    if config["schema"] != SCHEMA or type(config["max_policy_turns"]) is not int or config["max_policy_turns"] < 1:
        raise ValueError("Invalid decision horizon")
    if config.get("source") == "user_initial_v1":
        if config["max_policy_turns"] != 500 or config["alpha"] != 0.05 or config["task_efficiency_budget"] != dict.fromkeys(EFFICIENCY_BUDGET, 120):
            raise ValueError("Not the approved fixed v1 protocol")
    elif config.get("source", "calibration") != "calibration" or not all(re.fullmatch(r"[a-f0-9]{64}", config.get(key, "")) for key in ("manifest_sha256", "results_sha256")):
        raise ValueError("Missing frozen calibration evidence")
    budgets = config["task_efficiency_budget"]
    if not isinstance(budgets, dict) or budgets.keys() - EFFICIENCY_BUDGET.keys() or any(type(value) is not int or value < 1 for value in budgets.values()):
        raise ValueError("Invalid task reward budgets")
    alpha = config["alpha"]
    if type(alpha) not in (float, int) or not math.isfinite(alpha) or not 0 <= alpha <= 0.05 or bool(alpha) != bool(budgets):
        raise ValueError("Invalid success-only efficiency coefficient")
    return config


def for_episode(root, name):
    if not re.fullmatch(r"e[0-9]{6}", name):
        raise ValueError("Invalid episode ID")
    if name.startswith(("e00", "e6")):
        return None
    directory = root / "step372-calibration"
    if (directory / "HOLD.json").exists():
        raise RuntimeError("No optimizer sample is allowed during frozen calibration")
    return validate(json.loads((directory / "training-protocol.json").read_bytes()))


def digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest() if config is not None else None


def score(outcome, config):
    success = score_episode(outcome, efficiency=False)
    if config is None or not success or outcome.task not in config["task_efficiency_budget"]:
        return success
    return success + config["alpha"] * max(0.0, 1 - outcome.committed_turns / config["task_efficiency_budget"][outcome.task])


def boundary(natural_reason, turns, config):
    if config is not None and turns > config["max_policy_turns"]:
        raise RuntimeError("Policy exceeded its registered decision budget")
    if natural_reason:
        return natural_reason
    return "policy_turn_limit" if config is not None and turns == config["max_policy_turns"] else None
