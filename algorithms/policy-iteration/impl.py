"""Policy iteration: judge a policy exactly, then improve it

Value iteration on Day 52 swept Bellman backups and let the
policy fall out at the end. Policy iteration splits the job
in two and takes turns. Policy evaluation holds one policy
fixed and computes exactly what it is worth, sweeping the
value of each state to the reward that policy collects on
its next step plus the discounted value of where it lands,
until the numbers stop moving. Policy improvement then asks,
at every state, whether some other action beats the one the
policy currently takes, judging each candidate by the
evaluated values, and switches wherever the answer is yes.
Repeat until a full improvement pass changes nothing. At
that point the policy is optimal, and unlike value iteration
the method can say so outright: it stops because no action
anywhere looks better, not because the values drifted under
a tolerance. On a small grid it gets there in a handful of
rounds, far fewer than the sweeps value iteration needed,
because each round judges a whole policy at once instead of
nudging every value a single step. The catch is baked into
the promise. The certificate says optimal for the model it
was given, and the evaluation step grades every action
against that model's rewards, so a reward the model leaves
out is a reward the policy never learns to fear. Plan on a
grid that forgets the pit next to the goal and policy
iteration happily certifies a shortest path that strolls
along the bottom row, straight through the cell that ends
the real episode at -1. The planner did its job perfectly.
The model did not (numpy only).
Run: python algorithms/policy-iteration/impl.py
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


def evaluate_policy(rewards, terminals, policy, gamma=0.9, tol=1e-10,
                    max_iter=10000):
    """Return the exact values of one fixed policy.

    Sweeps replace each live state's value with the backup of
    the action the policy takes there, until the largest
    change in a sweep is at most tol. Terminal states keep a
    value of 0: the reward for an episode is paid on entering
    a terminal state, which is why the state next to a goal
    worth 1 has value 1 under any policy that steps into it.
    """
    rewards, terminals, gamma = _validate(rewards, terminals, gamma)
    policy = np.asarray(policy, dtype=int)
    if policy.shape != rewards.shape:
        raise ValueError("policy must match the rewards shape")
    live = ~terminals
    if np.any(live & ((policy < 0) | (policy >= len(ACTIONS)))):
        raise ValueError("live states need a policy action in range")
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")
    values = np.zeros(rewards.shape, dtype=float)
    for _ in range(int(max_iter)):
        new_values = values.copy()
        for row in range(rewards.shape[0]):
            for col in range(rewards.shape[1]):
                if terminals[row, col]:
                    continue
                action = int(policy[row, col])
                landed = next_state((row, col), action, rewards.shape)
                reward = rewards[landed]
                future = 0.0 if terminals[landed] else values[landed]
                new_values[row, col] = reward + gamma * future
        delta = float(np.max(np.abs(new_values - values)))
        values = new_values
        if delta <= tol:
            break
    return values


def policy_iteration(rewards, terminals, gamma=0.9, tol=1e-10,
                     max_iter=1000):
    """Run policy iteration and return (values, policy, rounds).

    Starts from the policy that takes action 0, up, in every
    live state, with -1 on terminal states. Each round first
    evaluates the current policy exactly, then switches every
    live state to the argmax of its backups, ties going to the
    lowest action index, in the order up, down, left, right.
    A round that changes no action ends the run, and the count
    of improvement rounds performed is returned. The final
    values are the exact values of the returned policy.
    """
    rewards, terminals, gamma = _validate(rewards, terminals, gamma)
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")
    policy = np.where(terminals, -1, 0).astype(int)
    values = np.zeros(rewards.shape, dtype=float)
    rounds = 0
    for rounds in range(1, int(max_iter) + 1):
        values = evaluate_policy(rewards, terminals, policy,
                                 gamma=gamma, tol=tol)
        changed = False
        for row in range(rewards.shape[0]):
            for col in range(rewards.shape[1]):
                if terminals[row, col]:
                    continue
                best = int(np.argmax(
                    q_values(rewards, terminals, values, gamma, (row, col))
                ))
                if best != int(policy[row, col]):
                    policy[row, col] = best
                    changed = True
        if not changed:
            break
    values = evaluate_policy(rewards, terminals, policy,
                             gamma=gamma, tol=tol)
    return values, policy, rounds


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


def planner_grid():
    """Return (rewards, terminals) for the demo grid with no pit.

    This is the model a careless planner might write down: the
    goal is there, but the pit cell is an ordinary cell that
    pays 0 and ends nothing. It is a model of the same grid
    with one reward quietly missing.
    """
    rewards, terminals = demo_grid()
    rewards[3, 2] = 0.0
    terminals[3, 2] = False
    return rewards, terminals


if __name__ == "__main__":
    rewards, terminals = corridor()
    values, policy, rounds = policy_iteration(rewards, terminals, gamma=0.9)
    print("One-row corridor, goal worth 1 at the right end, gamma 0.9")
    print(f"values after {rounds} improvement rounds "
          f"{np.round(values, 3).tolist()}")
    print("each step away from the goal costs one factor of 0.9,")
    print("and the policy points right in every cell")

    rewards, terminals = demo_grid()
    values, policy, rounds = policy_iteration(rewards, terminals, gamma=0.9)
    print("\n4 by 4 grid, goal at the bottom right, pit to its left")
    print(f"values after {rounds} improvement rounds")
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
    print(f"it reaches the goal in {len(path) - 1} moves,")
    print("staying one row above the pit until the last column")

    plan_rewards, plan_terminals = planner_grid()
    _, plan_policy, plan_rounds = policy_iteration(
        plan_rewards, plan_terminals, gamma=0.9
    )
    real_path = follow_policy((0, 0), plan_policy, terminals)
    print("\nSame grid planned on a model that leaves out the pit")
    print(f"the planner certifies its policy optimal in {plan_rounds} rounds")
    print(f"followed on the real grid it walks {real_path}")
    print("and the episode ends in the pit at -1, one cell short")
    print("of the goal. Policy iteration kept its promise exactly:")
    print("the policy is optimal for the model it was given, and")
    print("a reward the model forgets is a reward the policy")
    print("never learns to fear")
