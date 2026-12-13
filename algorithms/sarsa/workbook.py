"""SARSA workbook: fill in the TODOs, then run this file.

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


def choose_action(q_values, state, epsilon, rng):
    """TODO: with probability epsilon return a uniform random
    action, otherwise return the argmax of q_values at state,
    ties going to the lowest action index."""
    raise NotImplementedError("TODO: implement choose_action")


def sarsa(rewards, terminals, gamma=0.9, alpha=0.5,
          epsilon=0.1, episodes=4000, max_steps=100, seed=0):
    """TODO: start all action values at 0 and run episodes, each
    one beginning at a uniform random live state. Pick each
    action with choose_action, and after a move
    update the pair just used toward the reward plus gamma times
    the value of the pair actually chosen next, or just the
    reward when the move lands on a terminal. Return the values
    and the greedy policy, -1 on terminals."""
    raise NotImplementedError("TODO: implement sarsa")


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
        holder["out"] = sarsa(rewards, terminals, gamma=0.9)

    def _policy():
        if "out" not in holder:
            raise NotImplementedError("TODO: implement sarsa first")
        _, policy = holder["out"]
        if policy.tolist() != [[3, 3, 3, -1]]:
            raise AssertionError("policy should point right, terminal -1")

    def _values():
        if "out" not in holder:
            raise NotImplementedError("TODO: implement sarsa first")
        q_values, _ = holder["out"]
        if not np.allclose(q_values[0, :, 3][:3], [0.81, 0.9, 1.0],
                           atol=0.15):
            raise AssertionError("right values should sit near 0.81, 0.9, 1")

    results = [
        _check("sarsa", _corridor),
        _check("corridor policy points right", _policy),
        _check("corridor values near the hand count", _values),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_sarsa.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
