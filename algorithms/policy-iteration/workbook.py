"""Policy iteration workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def next_state(state, action, shape):
    """The state reached by action from state, walls holding position."""
    row = min(max(state[0] + ACTIONS[action][0], 0), shape[0] - 1)
    col = min(max(state[1] + ACTIONS[action][1], 0), shape[1] - 1)
    return (row, col)


def q_values(rewards, terminals, values, gamma, state):
    """TODO: return an array with, for each action, the reward of
    the state that action lands in plus gamma times that state's
    value, counting a terminal landing state's value as 0."""
    raise NotImplementedError("TODO: implement q_values")


def evaluate_policy(rewards, terminals, policy, gamma=0.9, tol=1e-10,
                    max_iter=10000):
    """TODO: start values at 0, sweep each live state's value to
    the backup of the action policy takes there until the
    largest change in a sweep is at most tol, and return the
    values."""
    raise NotImplementedError("TODO: implement evaluate_policy")


def policy_iteration(rewards, terminals, gamma=0.9, tol=1e-10,
                     max_iter=1000):
    """TODO: start from the policy that takes action 0 in every
    live state and -1 on terminals, then take turns: evaluate
    the policy exactly, then switch each live state to the
    argmax of its q_values. Stop when a round changes nothing.
    Return (values, policy, rounds)."""
    raise NotImplementedError("TODO: implement policy_iteration")


def _check(name, fn):
    try:
        fn()
    except NotImplementedError:
        print(f"[TODO] {name} is not implemented yet")
        return False
    except Exception as exc:  # noqa: BLE001 - workbook feedback, not a test
        print(f"[ERROR] {name} raised {type(exc).__name__}: {exc}")
        return False
    print(f"[OK] {name} runs")
    return True


if __name__ == "__main__":
    holder = {}

    def _corridor():
        rewards = np.zeros((1, 4))
        rewards[0, 3] = 1.0
        terminals = np.zeros((1, 4), dtype=bool)
        terminals[0, 3] = True
        holder["out"] = policy_iteration(rewards, terminals, gamma=0.9)

    def _values():
        if "out" not in holder:
            raise NotImplementedError("TODO: implement policy_iteration first")
        values, _, _ = holder["out"]
        if not np.allclose(values, [[0.81, 0.9, 1.0, 0.0]], atol=1e-8):
            raise AssertionError("corridor values should be 0.81, 0.9, 1, 0")

    def _policy():
        if "out" not in holder:
            raise NotImplementedError("TODO: implement policy_iteration first")
        _, policy, _ = holder["out"]
        if policy.tolist() != [[3, 3, 3, -1]]:
            raise AssertionError("policy should point right, terminal -1")

    results = [
        _check("policy_iteration", _corridor),
        _check("corridor values match the hand count", _values),
        _check("policy points right with -1 on the terminal", _policy),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_policy-iteration.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
