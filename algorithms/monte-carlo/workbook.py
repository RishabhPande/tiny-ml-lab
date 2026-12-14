"""Monte Carlo workbook: fill in the TODOs, then run this file.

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


def monte_carlo(rewards, terminals, policy, gamma=0.9,
                episodes=2000, max_steps=100, seed=0):
    """TODO: start all values at 0 and run episodes, each one
    beginning at a uniform random live state and following
    policy to a terminal or the step limit. Throw away any
    episode that runs out of steps. For a finished episode,
    work the returns out backwards and fold the return after
    the first visit to each state into a running mean. Return
    the values, with terminals at 0."""
    raise NotImplementedError("TODO: implement monte_carlo")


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
        policy = np.full((1, 4), 3, dtype=int)
        policy[0, 3] = -1
        holder["out"] = monte_carlo(rewards, terminals, policy,
                                    gamma=0.9)

    def _values():
        if "out" not in holder:
            raise NotImplementedError("TODO: implement monte_carlo first")
        values = holder["out"]
        if not np.allclose(values[0], [0.81, 0.9, 1.0, 0.0],
                           atol=0.01):
            raise AssertionError("values should sit at 0.81, 0.9, 1, 0")

    results = [
        _check("monte_carlo", _corridor),
        _check("corridor values match the hand count", _values),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_monte-carlo.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
