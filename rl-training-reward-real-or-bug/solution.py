"""Generic audit for reinforcement-learning dispatch problems.

Checks a trained policy against physics (state must stay in bounds and balance
against inflow and outflow) and against a provable ceiling computed by dynamic
programming. A reward curve alone cannot tell a good policy from a policy that
found a hole in the simulator; these checks can.
"""
from typing import Callable, Sequence


def audit_episode(ledger: Sequence[dict], min_state: float = 0.0,
                   max_state: float = 1.0, tol: float = 1e-6) -> list:
    """Flag every step where the state leaves its bounds or fails to balance.

    Each entry in `ledger` is a dict with keys: state (value after the step),
    in_amt (added this step), out_amt (removed this step). The state before
    the step is inferred from the previous row, or from row['start_state']
    on the first row if present.
    """
    problems = []
    for i, row in enumerate(ledger):
        state = row["state"]
        if state < min_state - tol or state > max_state + tol:
            problems.append({"t": row.get("t", i), "reason": "out_of_bounds", "state": state})
            continue
        prev = ledger[i - 1]["state"] if i > 0 else row.get(
            "start_state", state + row["in_amt"] - row["out_amt"])
        expected = prev + row["in_amt"] - row["out_amt"]
        if abs(expected - state) > tol:
            problems.append({"t": row.get("t", i), "reason": "conservation",
                              "expected": expected, "actual": state})
    return problems


def optimal_profit(prices: Sequence[float], step_reward: Callable[[int, float], float],
                    levels: int, start_level: int, actions=(0, 1, 2)) -> float:
    """Best possible profit with perfect foresight, by backward induction.

    `step_reward(action, price)` returns the reward of taking `action` at one
    hour's price. Action 1 moves the state up one level, action 2 moves it
    down one level, action 0 holds. The caller is responsible for making sure
    those are the only state-changing actions.
    """
    value = [0.0] * (levels + 1)
    for price in reversed(prices):
        new_value = [float("-inf")] * (levels + 1)
        for level in range(levels + 1):
            options = [value[level]]  # action 0: hold
            if level < levels:
                options.append(step_reward(1, price) + value[level + 1])
            if level > 0:
                options.append(step_reward(2, price) + value[level - 1])
            new_value[level] = max(options)
        value = new_value
    return value[start_level]


def ceiling_check(actual_profit: float, ceiling: float, tolerance: float = 1.02) -> bool:
    """True if `actual_profit` exceeds the provable ceiling by more than `tolerance`.

    A result above the ceiling, even a bit beyond float error, means the
    simulator or the scoring is wrong, not that the policy is unusually good.
    """
    if ceiling <= 0:
        return actual_profit > tolerance
    return actual_profit > ceiling * tolerance
