"""Monte Carlo prediction: learn values by averaging whole episodes

Value iteration and policy iteration planned with a model of
the grid, and SARSA updated after every single step. Monte
Carlo needs no model and no bootstrapping. It simply plays
whole episodes under a fixed policy, waits until an episode
ends, adds up the discounted rewards that actually came back
after each state, the return, and averages those returns over
many episodes. The average settles on the true value of the
policy, because the return is the very thing the value is
defined to predict, sampled instead of computed. This file
uses first-visit Monte Carlo: when an episode visits a state
twice, only the return after the first visit counts, so each
episode gives each state at most one clean sample. Episodes
start at uniform random live states, exploring starts, so
every state gets sampled even under a fixed policy. On a
small grid with deterministic moves the returns never vary,
so the averages land exactly on the hand count. The price of
learning only from finished episodes is total: an episode
that never ends has no return, ever. Point the policy up in
every cell of the demo grid and the agent walks to the top
row and bumps the wall there forever. Episode after episode
is cut off at the step limit and thrown away, because a
partial episode has no return to average, and after hundreds
of episodes every value is still exactly zero. No bug, no
bad luck: a method that learns from complete episodes alone
can learn nothing at all from an episode that never
completes (numpy only).
Run: python algorithms/monte-carlo/impl.py
"""

import numpy as np

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ARROWS = ("^", "v", "<", ">")


def next_state(state, action, shape):
    """Return the state reached by taking action from state.

    Movement is deterministic and a step that would leave the
    grid stays in place, like walking into a wall.
    """
    row = min(max(state[0] + ACTIONS[action][0], 0), shape[0] - 1)
    col = min(max(state[1] + ACTIONS[action][1], 0), shape[1] - 1)
    return (row, col)


def _validate(rewards, terminals, policy, gamma):
    rewards = np.asarray(rewards, dtype=float)
    terminals = np.asarray(terminals, dtype=bool)
    policy = np.asarray(policy, dtype=int)
    if rewards.ndim != 2 or rewards.size == 0:
        raise ValueError("rewards must be a non-empty 2D array")
    if terminals.shape != rewards.shape:
        raise ValueError("terminals must match the rewards shape")
    if policy.shape != rewards.shape:
        raise ValueError("policy must match the rewards shape")
    if not np.all(np.isfinite(rewards)):
        raise ValueError("rewards must be finite")
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gamma must lie between 0 and 1")
    if np.any((policy < -1) | (policy >= len(ACTIONS))):
        raise ValueError("policy actions must lie in -1 to 3")
    if np.any(policy[~terminals] < 0):
        raise ValueError("live states need a real action, not -1")
    return rewards, terminals, policy, float(gamma)


def monte_carlo(rewards, terminals, policy, gamma=0.9,
                episodes=2000, max_steps=100, seed=0):
    """Run first-visit Monte Carlo prediction and return values.

    Each episode starts at a uniform random live state and
    follows policy until it enters a terminal state or runs
    out of steps. An episode that reaches a terminal has its
    returns worked out backwards, and the first visit to each
    state in it folds that state's return into a running mean.
    An episode that runs out of steps is thrown away whole: a
    partial episode has no return, so it teaches nothing.
    Terminal states keep a value of 0.
    """
    rewards, terminals, policy, gamma = _validate(
        rewards, terminals, policy, gamma
    )
    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(max_steps) <= 0:
        raise ValueError("max_steps must be positive")
    live = [tuple(cell) for cell in np.argwhere(~terminals)]
    if not live:
        raise ValueError("the grid needs at least one live state")
    rng = np.random.default_rng(int(seed))
    values = np.zeros(rewards.shape, dtype=float)
    counts = np.zeros(rewards.shape, dtype=int)
    for _ in range(int(episodes)):
        state = live[int(rng.integers(len(live)))]
        states = [state]
        collected = []
        finished = False
        for _ in range(int(max_steps)):
            landed = next_state(state, int(policy[state]),
                                rewards.shape)
            collected.append(float(rewards[landed]))
            states.append(landed)
            state = landed
            if terminals[landed]:
                finished = True
                break
        if not finished:
            continue
        returns = [0.0] * len(collected)
        running = 0.0
        for i in range(len(collected) - 1, -1, -1):
            running = collected[i] + gamma * running
            returns[i] = running
        seen = set()
        for i, visited in enumerate(states[:-1]):
            if visited in seen:
                continue
            seen.add(visited)
            counts[visited] += 1
            values[visited] += (
                returns[i] - values[visited]
            ) / counts[visited]
    values[terminals] = 0.0
    return values


def corridor():
    """Return (rewards, terminals, policy) for a 4-cell corridor.

    The last cell is a terminal goal that pays 1 on entry and
    the policy moves right everywhere, so the true values at a
    discount of 0.9 are easy to check by hand: 0.81, 0.9, 1, 0.
    """
    rewards = np.zeros((1, 4))
    rewards[0, 3] = 1.0
    terminals = np.zeros((1, 4), dtype=bool)
    terminals[0, 3] = True
    policy = np.full((1, 4), 3, dtype=int)
    policy[0, 3] = -1
    return rewards, terminals, policy


def demo_grid():
    """Return (rewards, terminals, policy) for the 4 by 4 grid.

    The goal sits at the bottom right corner and pays 1 on
    entry. The cell to its left is a pit that pays -1 on entry.
    Both are terminal. The policy walks right along each row
    and down the right column, and up out of the bottom row,
    so it reaches the goal from everywhere and never enters
    the pit. Every other move pays 0.
    """
    rewards = np.zeros((4, 4))
    rewards[3, 3] = 1.0
    rewards[3, 2] = -1.0
    terminals = np.zeros((4, 4), dtype=bool)
    terminals[3, 3] = True
    terminals[3, 2] = True
    policy = np.array([
        [3, 3, 3, 1],
        [3, 3, 3, 1],
        [3, 3, 3, 1],
        [0, 0, -1, -1],
    ], dtype=int)
    return rewards, terminals, policy


if __name__ == "__main__":
    rewards, terminals, policy = corridor()
    values = monte_carlo(rewards, terminals, policy, gamma=0.9)
    print("One-row corridor, goal worth 1 at the right end, gamma 0.9")
    print(f"learned values {np.round(values, 3).tolist()}")
    print("the hand count is 0.81, 0.9, 1, 0, and the match is")
    print("exact because the moves never vary, so every return")
    print("after a state is the same number, ready to average")

    rewards, terminals, policy = demo_grid()
    values = monte_carlo(rewards, terminals, policy, gamma=0.9)
    print("\n4 by 4 grid, goal at the bottom right, pit to its left")
    print("learned values under the demo policy")
    print(np.round(values, 2))
    print("policy (dot marks a terminal cell)")
    for row in range(4):
        line = " ".join(
            "." if terminals[row, col] else ARROWS[policy[row, col]]
            for col in range(4)
        )
        print(line)
    print(f"value of the top left corner {values[0, 0]:.3f}, the")
    print("hand count for 6 moves to the goal, 0.9 to the 5th")

    stuck = np.full((4, 4), 0, dtype=int)
    stuck[terminals] = -1
    values = monte_carlo(rewards, terminals, stuck, gamma=0.9,
                         episodes=300)
    print("\nSame grid, policy pointing up in every live cell")
    print(f"every learned value is still zero: "
          f"{bool(np.all(values == 0.0))}")
    print("the agent walks to the top row and bumps the wall")
    print("there forever, no episode ever ends, and a method")
    print("that learns only from complete episodes gets no")
    print("return to average, however long it is left running")
