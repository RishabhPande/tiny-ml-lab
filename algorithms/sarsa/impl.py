"""SARSA: learn from the action you actually take next

Value iteration and policy iteration planned with a model of
the grid. SARSA has no model. It learns by doing: start in a
state, take an action, collect the reward, land in the next
state, and then look at the action it is actually about to
take from there. The update nudges the value of the pair it
just used toward the reward plus the discounted value of
that next pair, the one named by the letters themselves:
state, action, reward, state, action. Because the update
grades the policy that is really being followed, exploration
included, SARSA is called on-policy. Its estimates are
honest about the behaviour that produced them, wobbles and
all, where an off-policy method grades the greedy policy it
wishes it were following. The price of that honesty is that
exploration is not a detail, it is the whole supply of
evidence. Act epsilon-greedy, with a real chance of trying
something other than the current best, start episodes all
over the grid so every corner gets visited, and the agent
learns a policy that walks a small grid to its goal. Set epsilon to zero and the supply dries up at the
first tie: every value starts at zero, ties go to the first
action, up, so from wherever an episode starts the agent
walks up to the top row and bumps the wall there. No episode
ever reaches a terminal cell, every update grades a pair
against another zero pair, and it learns exactly nothing,
forever. No bug, no bad luck: an
on-policy learner cannot grade an action it never takes
(numpy only).
Run: python algorithms/sarsa/impl.py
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


def _validate(rewards, terminals, gamma):
    rewards = np.asarray(rewards, dtype=float)
    terminals = np.asarray(terminals, dtype=bool)
    if rewards.ndim != 2 or rewards.size == 0:
        raise ValueError("rewards must be a non-empty 2D array")
    if terminals.shape != rewards.shape:
        raise ValueError("terminals must match the rewards shape")
    if not np.all(np.isfinite(rewards)):
        raise ValueError("rewards must be finite")
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gamma must lie between 0 and 1")
    return rewards, terminals, float(gamma)


def choose_action(q_values, state, epsilon, rng):
    """Return an epsilon-greedy action for state.

    With probability epsilon a uniform random action is taken,
    and otherwise the argmax of the state's values, with ties
    going to the lowest action index, in the order up, down,
    left, right.
    """
    if rng.random() < epsilon:
        return int(rng.integers(len(ACTIONS)))
    return int(np.argmax(q_values[state]))


def sarsa(rewards, terminals, gamma=0.9, alpha=0.5,
          epsilon=0.1, episodes=4000, max_steps=100, seed=0):
    """Run SARSA and return (q_values, policy).

    q_values has one row of four action values per state. Each
    episode starts at a uniform random live state, exploring
    starts, so every pair can be visited even though the
    greedy action early on is just the first tie, up. Actions
    are epsilon-greedy in the current values. After every move
    the pair just used is updated toward the reward collected
    plus gamma times the value of the pair actually chosen
    next, or just the reward when the move lands on a terminal
    state. Terminal states keep values of 0 and a policy of
    -1. The returned policy is greedy in the learned values,
    ties going to the lowest action index.
    """
    rewards, terminals, gamma = _validate(rewards, terminals, gamma)
    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    if not 0.0 <= float(epsilon) <= 1.0:
        raise ValueError("epsilon must lie between 0 and 1")
    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(max_steps) <= 0:
        raise ValueError("max_steps must be positive")
    live = [tuple(cell) for cell in np.argwhere(~terminals)]
    if not live:
        raise ValueError("the grid needs at least one live state")
    rng = np.random.default_rng(int(seed))
    q_values = np.zeros(rewards.shape + (len(ACTIONS),), dtype=float)
    for _ in range(int(episodes)):
        state = live[int(rng.integers(len(live)))]
        action = choose_action(q_values, state, float(epsilon), rng)
        for _ in range(int(max_steps)):
            landed = next_state(state, action, rewards.shape)
            reward = float(rewards[landed])
            if terminals[landed]:
                target = reward
                q_values[state][action] += float(alpha) * (
                    target - q_values[state][action]
                )
                break
            next_action = choose_action(
                q_values, landed, float(epsilon), rng
            )
            target = reward + gamma * float(q_values[landed][next_action])
            q_values[state][action] += float(alpha) * (
                target - q_values[state][action]
            )
            state, action = landed, next_action
    q_values[terminals] = 0.0
    return q_values, greedy_policy(q_values, terminals)


def greedy_policy(q_values, terminals):
    """Return the greedy policy for q_values, -1 on terminals."""
    q_values = np.asarray(q_values, dtype=float)
    terminals = np.asarray(terminals, dtype=bool)
    if q_values.shape != terminals.shape + (len(ACTIONS),):
        raise ValueError("q_values must have shape terminals + (4,)")
    policy = np.argmax(q_values, axis=2).astype(int)
    policy[terminals] = -1
    return policy


def follow_policy(start, policy, terminals, max_steps=100):
    """Follow policy from start and return the list of states visited.

    The list includes the start and stops as soon as a terminal
    state is entered, or when max_steps moves have been made,
    whichever comes first.
    """
    terminals = np.asarray(terminals, dtype=bool)
    policy = np.asarray(policy, dtype=int)
    if policy.shape != terminals.shape:
        raise ValueError("policy must match the terminals shape")
    if int(max_steps) < 0:
        raise ValueError("max_steps must be non-negative")
    state = (int(start[0]), int(start[1]))
    if not (0 <= state[0] < terminals.shape[0]
            and 0 <= state[1] < terminals.shape[1]):
        raise ValueError("start is out of range")
    path = [state]
    for _ in range(int(max_steps)):
        if terminals[state]:
            break
        action = int(policy[state])
        if action < 0:
            break
        state = next_state(state, action, terminals.shape)
        path.append(state)
    return path


def corridor():
    """Return (rewards, terminals) for a one-row corridor of 4 cells.

    The last cell is a terminal goal. Entering it pays 1 and
    every other move pays 0, so the optimal values at a discount
    of 0.9 are easy to check by hand: 0.81, 0.9, 1, 0.
    """
    rewards = np.zeros((1, 4))
    rewards[0, 3] = 1.0
    terminals = np.zeros((1, 4), dtype=bool)
    terminals[0, 3] = True
    return rewards, terminals


def demo_grid():
    """Return (rewards, terminals) for the 4 by 4 demo grid.

    The goal sits at the bottom right corner and pays 1 on
    entry. The cell to its left is a pit that pays -1 on entry.
    Both are terminal. Every other move pays 0.
    """
    rewards = np.zeros((4, 4))
    rewards[3, 3] = 1.0
    rewards[3, 2] = -1.0
    terminals = np.zeros((4, 4), dtype=bool)
    terminals[3, 3] = True
    terminals[3, 2] = True
    return rewards, terminals


if __name__ == "__main__":
    rewards, terminals = corridor()
    q_values, policy = sarsa(rewards, terminals, gamma=0.9)
    print("One-row corridor, goal worth 1 at the right end, gamma 0.9")
    print("learned value of moving right in each cell "
          f"{np.round(q_values[:, :, 3], 3).tolist()}")
    print("the hand count is 0.81, 0.9, 1, and the policy "
          f"points right everywhere: {policy.tolist()}")

    rewards, terminals = demo_grid()
    q_values, policy = sarsa(rewards, terminals, gamma=0.9)
    print("\n4 by 4 grid, goal at the bottom right, pit to its left")
    print("learned state values, the best action value per cell")
    print(np.round(np.max(q_values, axis=2), 2))
    print("greedy policy (dot marks a terminal cell)")
    for row in range(4):
        line = " ".join(
            "." if terminals[row, col] else ARROWS[policy[row, col]]
            for col in range(4)
        )
        print(line)
    path = follow_policy((0, 0), policy, terminals)
    print(f"greedy path from the top left corner {path}")
    print(f"it reaches the goal in {len(path) - 1} moves "
          "and never enters the pit")

    q_stuck, stuck_policy = sarsa(
        rewards, terminals, gamma=0.9, epsilon=0.0
    )
    stuck_path = follow_policy((0, 0), stuck_policy, terminals,
                               max_steps=10)
    print("\nSame grid trained with epsilon 0, no exploration at all")
    print(f"every learned value is still zero: "
          f"{bool(np.all(q_stuck == 0.0))}")
    print(f"the greedy policy points up everywhere, and following "
          f"it from the corner gives {stuck_path}")
    print("the only move it ever makes is up, so no episode ever")
    print("reaches a terminal cell, and every update grades a pair")
    print("against another zero pair. An on-policy learner cannot")
    print("action it never takes")
