"""Value iteration: plan by sweeping Bellman backups to convergence

Q-learning on Day 20 learned action values from sampled steps,
never knowing the model. Value iteration is the planning twin:
give it the model, the reward of every state and which states
end the episode, and it computes the best possible value of
every state exactly. Start with V at zero everywhere. One sweep
replaces each non-terminal V(s) with the best over actions of
the reward for the state that action lands in, plus the
discounted value of that landing state. Repeat until no value
moves by more than a tiny tolerance. The greedy policy, at each
state the action with the highest backup, is then optimal for
the model it was given. On a small grid the sweeps settle in
dozens of passes and the values carry a clean story: one step
from a goal worth 1 the value is 1, two steps away it is the
discount times 1, three steps away the discount squared, the
reward fading by exactly one factor of gamma per step of
distance. That fading is also the failure. The discount is how
far ahead the planner can see, and at gamma equal to 0 it sees
nothing past the next step at all. A state two steps from the
goal gets a backup of 0 from every action, because no single
step lands on the reward, so every action ties at 0 and the
tie-break picks the first one, up, which in a one-row corridor
means stay where you are. The greedy policy loops in place
forever, one step of clear air away from a goal it values
correctly from up close (numpy only).
Run: python algorithms/value-iteration/impl.py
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


def q_values(rewards, terminals, values, gamma, state):
    """Return the one-step backup value of every action at state."""
    out = np.empty(len(ACTIONS), dtype=float)
    for action in range(len(ACTIONS)):
        landed = next_state(state, action, rewards.shape)
        reward = rewards[landed]
        future = 0.0 if terminals[landed] else values[landed]
        out[action] = reward + gamma * future
    return out


def value_iteration(rewards, terminals, gamma=0.9, tol=1e-10,
                    max_iter=10000):
    """Run value iteration and return (values, policy, sweeps).

    Terminal states keep a value of 0 and a policy of -1: the
    reward for an episode is paid on entering a terminal state,
    which is why the state next to a goal worth 1 has value 1.
    The policy at a non-terminal state is the argmax of its
    backups, ties going to the lowest action index, in the
    order up, down, left, right. Iteration stops when the
    largest change in one sweep is at most tol.
    """
    rewards, terminals, gamma = _validate(rewards, terminals, gamma)
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")
    values = np.zeros(rewards.shape, dtype=float)
    policy = np.full(rewards.shape, -1, dtype=int)
    sweeps = 0
    for sweeps in range(1, int(max_iter) + 1):
        new_values = values.copy()
        for row in range(rewards.shape[0]):
            for col in range(rewards.shape[1]):
                if terminals[row, col]:
                    continue
                new_values[row, col] = np.max(
                    q_values(rewards, terminals, values, gamma, (row, col))
                )
        delta = float(np.max(np.abs(new_values - values)))
        values = new_values
        if delta <= tol:
            break
    for row in range(rewards.shape[0]):
        for col in range(rewards.shape[1]):
            if terminals[row, col]:
                continue
            policy[row, col] = int(np.argmax(
                q_values(rewards, terminals, values, gamma, (row, col))
            ))
    return values, policy, sweeps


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
    values, policy, sweeps = value_iteration(rewards, terminals, gamma=0.9)
    print("One-row corridor, goal worth 1 at the right end, gamma 0.9")
    print(f"values after {sweeps} sweeps {np.round(values, 3).tolist()}")
    print("each step away from the goal costs one factor of 0.9,")
    print("and the policy points right in every cell")

    rewards, terminals = demo_grid()
    values, policy, sweeps = value_iteration(rewards, terminals, gamma=0.9)
    print("\n4 by 4 grid, goal at the bottom right, pit to its left")
    print(f"values after {sweeps} sweeps")
    print(np.round(values, 2))
    print("policy (dot marks a terminal cell)")
    for row in range(4):
        line = " ".join(
            "." if terminals[row, col] else ARROWS[policy[row, col]]
            for col in range(4)
        )
        print(line)
    path = follow_policy((0, 0), policy, terminals)
    print(f"greedy path from the top left corner {path}")
    print(f"it reaches the goal in {len(path) - 1} moves and")
    print("staying one row above the pit until the last column")

    values0, policy0, _ = value_iteration(
        *corridor(), gamma=0.0
    )
    path0 = follow_policy((0, 0), policy0, corridor()[1], max_steps=20)
    print("\nSame corridor with gamma set to 0, pure myopia")
    print(f"values {np.round(values0, 3).tolist()}")
    print(f"greedy path from the left end in 20 moves {path0}")
    print("the cell next to the goal is valued right, but two")
    print("steps away every action backs up to 0, the tie goes")
    print("to up, up is a wall, and the planner sits still")
    print("forever. A discount of zero is a planner that can")
    print("only see the reward it is already standing next to")
