# q_learning_gridworld.py
# CSE 445 Assignment 3, Problem 1(d)
# Tabular Q-learning on a 2x2 GridWorld

import numpy as np
import matplotlib
matplotlib.use("Agg")          # save the plot to a file, no window needed
import matplotlib.pyplot as plt

# ---------- Settings ----------
ALPHA = 0.1        # learning rate
GAMMA = 0.9        # discount factor
EPSILON = 0.1      # exploration probability
EPISODES = 500
SEED = 42

# ---------- Environment ----------
# The assignment figure draws (0,1) above (0,0) and (1,0) to its right,
# so the first number changes with LEFT/RIGHT and the second with UP/DOWN.
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
START, GOAL = (0, 0), (1, 1)


def step(state, action):
    """Take one action. Returns next_state, reward, done."""
    dx, dy = MOVES[action]
    next_state = (state[0] + dx, state[1] + dy)
    if next_state not in STATES:       # hit the boundary, so stay in place
        next_state = state
    done = next_state == GOAL
    reward = 1 if done else 0
    return next_state, reward, done


# ---------- Agent ----------
def choose_action(Q, s, rng):
    """Epsilon-greedy selection. Ties are broken randomly."""
    if rng.random() < EPSILON:
        return rng.integers(len(ACTIONS))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return rng.choice(best)


def train(episodes):
    rng = np.random.default_rng(SEED)
    Q = np.zeros((len(STATES), len(ACTIONS)))
    steps_per_episode = []

    for _ in range(episodes):
        state, done, steps = START, False, 0
        while not done:
            s = STATES.index(state)
            a = choose_action(Q, s, rng)
            next_state, reward, done = step(state, ACTIONS[a])
            s_next = STATES.index(next_state)

            # Q-learning update (Q of the goal state always stays 0)
            target = reward + GAMMA * Q[s_next].max()
            Q[s, a] += ALPHA * (target - Q[s, a])

            state = next_state
            steps += 1
        steps_per_episode.append(steps)
    return Q, steps_per_episode


def print_q_table(Q):
    print(f"{'State':<10}" + "".join(f"{a:>10}" for a in ACTIONS))
    for s, state in enumerate(STATES):
        print(f"{str(state):<10}" + "".join(f"{q:>10.4f}" for q in Q[s]))


if __name__ == "__main__":
    Q, steps = train(EPISODES)

    print(f"Final Q-table after {EPISODES} episodes")
    print_q_table(Q)

    print("\nGreedy policy")
    for s, state in enumerate(STATES):
        if state != GOAL:
            print(f"{state} -> {ACTIONS[Q[s].argmax()]}")

    print(f"\nAverage steps, first 20 episodes: {np.mean(steps[:20]):.2f}")
    print(f"Average steps, last 100 episodes: {np.mean(steps[-100:]):.2f}")

    plt.figure(figsize=(7, 3.5))
    plt.plot(range(1, EPISODES + 1), steps, linewidth=0.9)
    plt.axhline(2, color="red", linestyle="--", label="Shortest path (2 steps)")
    plt.xlabel("Episode")
    plt.ylabel("Steps to reach goal")
    plt.title("Q-learning on the 2x2 GridWorld")
    plt.legend()
    plt.tight_layout()
    plt.savefig("steps_per_episode.png", dpi=150)
