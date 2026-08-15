"""Reinforcement learning: Q-Learning and a simplified DQN, demonstrated on
a small custom GridWorld environment (RL doesn't operate on an uploaded
tabular dataset, so these pages are self-contained simulations).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.neural_network import MLPRegressor

from core.model_result import ModelResult

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ACTION_ARROWS = ["↑", "↓", "←", "→"]


class GridWorld:
    def __init__(self, size: int = 5, n_pits: int = 2, seed: int = 42):
        self.size = size
        rng = np.random.default_rng(seed)
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        cells = [(r, c) for r in range(size) for c in range(size) if (r, c) not in (self.start, self.goal)]
        idx = rng.choice(len(cells), size=min(n_pits, len(cells)), replace=False)
        self.pits = {cells[i] for i in idx}

    def reset(self):
        return self.start

    def step(self, state, action_idx):
        dr, dc = ACTIONS[action_idx]
        r, c = state[0] + dr, state[1] + dc
        r = min(max(r, 0), self.size - 1)
        c = min(max(c, 0), self.size - 1)
        new_state = (r, c)
        if new_state == self.goal:
            return new_state, 10.0, True
        if new_state in self.pits:
            return new_state, -10.0, True
        return new_state, -1.0, False

    def state_index(self, state):
        return state[0] * self.size + state[1]


def _reward_curve(rewards: list[float], title: str) -> go.Figure:
    window = max(len(rewards) // 20, 1)
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=rewards, mode="lines", name="Episode reward", opacity=0.3))
    fig.add_trace(go.Scatter(y=smoothed, mode="lines", name=f"Moving average ({window})", line=dict(width=3)))
    fig.update_layout(title=title, xaxis_title="Episode", yaxis_title="Total reward")
    return fig


def _policy_heatmap(env: GridWorld, values: np.ndarray, best_actions: np.ndarray, title: str) -> go.Figure:
    size = env.size
    z = values.reshape(size, size)
    fig = go.Figure(go.Heatmap(z=z, colorscale="Blues", showscale=True))
    annotations = []
    for r in range(size):
        for c in range(size):
            if (r, c) == env.goal:
                text = "G"
            elif (r, c) in env.pits:
                text = "X"
            else:
                text = ACTION_ARROWS[best_actions[r * size + c]]
            annotations.append(dict(x=c, y=r, text=text, showarrow=False, font=dict(color="black", size=16)))
    fig.update_layout(title=title, annotations=annotations, yaxis=dict(autorange="reversed"))
    return fig


def run_q_learning(
    grid_size: int = 5,
    n_pits: int = 2,
    n_episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 0.2,
    max_steps: int = 100,
    seed: int = 42,
) -> ModelResult:
    env = GridWorld(grid_size, n_pits, seed=seed)
    rng = np.random.default_rng(seed)
    n_states = grid_size * grid_size
    Q = np.zeros((n_states, len(ACTIONS)))

    episode_rewards = []
    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0.0
        for _ in range(max_steps):
            s_idx = env.state_index(state)
            if rng.random() < epsilon:
                a = rng.integers(0, len(ACTIONS))
            else:
                a = int(np.argmax(Q[s_idx]))
            next_state, reward, done = env.step(state, a)
            ns_idx = env.state_index(next_state)
            Q[s_idx, a] += alpha * (reward + gamma * np.max(Q[ns_idx]) * (not done) - Q[s_idx, a])
            state = next_state
            total_reward += reward
            if done:
                break
        episode_rewards.append(total_reward)

    values = Q.max(axis=1)
    best_actions = Q.argmax(axis=1)

    return ModelResult(
        title="Q-Learning (tabular) on GridWorld",
        summary_text=(
            f"{grid_size}x{grid_size} GridWorld, {n_pits} pits, {n_episodes} training episodes. "
            f"alpha={alpha}, gamma={gamma}, epsilon={epsilon} (epsilon-greedy)."
        ),
        stats={
            "Avg reward (last 10%)": float(np.mean(episode_rewards[-max(len(episode_rewards) // 10, 1):])),
            "Avg reward (first 10%)": float(np.mean(episode_rewards[: max(len(episode_rewards) // 10, 1)])),
            "N episodes": n_episodes,
        },
        fitted_model=Q,
        plots={
            "Reward curve": _reward_curve(episode_rewards, "Q-Learning training reward per episode"),
            "Learned policy / value": _policy_heatmap(env, values, best_actions, "Learned value function & greedy policy"),
        },
    )


def run_sarsa(
    grid_size: int = 5,
    n_pits: int = 2,
    n_episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 0.2,
    max_steps: int = 100,
    seed: int = 42,
) -> ModelResult:
    """SARSA — on-policy alternative to Q-Learning. Updates use the value of
    the action the (epsilon-greedy) policy actually takes next, rather than
    the max over all actions — so SARSA learns the value of the policy it is
    actually following, including its exploration, and tends to learn safer
    (more conservative) paths around penalty states than Q-Learning."""
    env = GridWorld(grid_size, n_pits, seed=seed)
    rng = np.random.default_rng(seed)
    n_states = grid_size * grid_size
    Q = np.zeros((n_states, len(ACTIONS)))

    def epsilon_greedy(s_idx):
        if rng.random() < epsilon:
            return int(rng.integers(0, len(ACTIONS)))
        return int(np.argmax(Q[s_idx]))

    episode_rewards = []
    for ep in range(n_episodes):
        state = env.reset()
        s_idx = env.state_index(state)
        a = epsilon_greedy(s_idx)
        total_reward = 0.0
        for _ in range(max_steps):
            next_state, reward, done = env.step(state, a)
            ns_idx = env.state_index(next_state)
            a_next = epsilon_greedy(ns_idx)
            Q[s_idx, a] += alpha * (reward + gamma * Q[ns_idx, a_next] * (not done) - Q[s_idx, a])
            state, s_idx, a = next_state, ns_idx, a_next
            total_reward += reward
            if done:
                break
        episode_rewards.append(total_reward)

    values = Q.max(axis=1)
    best_actions = Q.argmax(axis=1)

    return ModelResult(
        title="SARSA (on-policy) on GridWorld",
        summary_text=(
            f"{grid_size}x{grid_size} GridWorld, {n_pits} pits, {n_episodes} training episodes. "
            f"alpha={alpha}, gamma={gamma}, epsilon={epsilon} (on-policy epsilon-greedy updates)."
        ),
        stats={
            "Avg reward (last 10%)": float(np.mean(episode_rewards[-max(len(episode_rewards) // 10, 1):])),
            "Avg reward (first 10%)": float(np.mean(episode_rewards[: max(len(episode_rewards) // 10, 1)])),
            "N episodes": n_episodes,
        },
        fitted_model=Q,
        plots={
            "Reward curve": _reward_curve(episode_rewards, "SARSA training reward per episode"),
            "Learned policy / value": _policy_heatmap(env, values, best_actions, "Learned value function & greedy policy"),
        },
    )


def run_dqn(
    grid_size: int = 5,
    n_pits: int = 2,
    n_episodes: int = 300,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_episodes: int = 200,
    max_steps: int = 100,
    batch_size: int = 32,
    replay_capacity: int = 2000,
    seed: int = 42,
) -> ModelResult:
    env = GridWorld(grid_size, n_pits, seed=seed)
    rng = np.random.default_rng(seed)

    def encode(state):
        return np.array([state[0] / (grid_size - 1), state[1] / (grid_size - 1)])

    net = MLPRegressor(hidden_layer_sizes=(32, 16), warm_start=True, max_iter=1, random_state=seed)
    net.partial_fit(np.zeros((2, 2)), np.zeros((2, len(ACTIONS))))  # cold-start init

    replay: list[tuple] = []
    episode_rewards = []

    for ep in range(n_episodes):
        epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * ep / epsilon_decay_episodes)
        state = env.reset()
        total_reward = 0.0
        for _ in range(max_steps):
            s_enc = encode(state)
            if rng.random() < epsilon:
                a = rng.integers(0, len(ACTIONS))
            else:
                a = int(np.argmax(net.predict(s_enc.reshape(1, -1))[0]))
            next_state, reward, done = env.step(state, a)
            replay.append((s_enc, a, reward, encode(next_state), done))
            if len(replay) > replay_capacity:
                replay.pop(0)
            state = next_state
            total_reward += reward

            if len(replay) >= batch_size:
                idx = rng.choice(len(replay), size=batch_size, replace=False)
                batch = [replay[i] for i in idx]
                S = np.array([b[0] for b in batch])
                S2 = np.array([b[3] for b in batch])
                current_q = net.predict(S)
                next_q = net.predict(S2)
                targets = current_q.copy()
                for i, (_, a_b, r_b, _, done_b) in enumerate(batch):
                    targets[i, a_b] = r_b + (0 if done_b else gamma * np.max(next_q[i]))
                net.partial_fit(S, targets)

            if done:
                break
        episode_rewards.append(total_reward)

    # Derive greedy policy / value grid from the trained network
    all_states = np.array([encode((r, c)) for r in range(grid_size) for c in range(grid_size)])
    q_all = net.predict(all_states)
    values = q_all.max(axis=1)
    best_actions = q_all.argmax(axis=1)

    return ModelResult(
        title="DQN (simplified) on GridWorld",
        summary_text=(
            f"Custom simplified DQN: a small MLPRegressor (scikit-learn) approximates Q-values from "
            f"experience-replay minibatches. No target network / prioritized replay — this is an "
            f"educational simplification, not a production DQN. {n_episodes} training episodes."
        ),
        stats={
            "Avg reward (last 10%)": float(np.mean(episode_rewards[-max(len(episode_rewards) // 10, 1):])),
            "Avg reward (first 10%)": float(np.mean(episode_rewards[: max(len(episode_rewards) // 10, 1)])),
            "N episodes": n_episodes,
            "Replay buffer size (final)": len(replay),
        },
        fitted_model=net,
        plots={
            "Reward curve": _reward_curve(episode_rewards, "DQN training reward per episode"),
            "Learned policy / value": _policy_heatmap(env, values, best_actions, "DQN-derived value function & greedy policy"),
        },
        is_custom_implementation=True,
    )


def run_multi_armed_bandit(
    n_arms: int = 5,
    n_rounds: int = 1000,
    strategy: str = "Epsilon-Greedy",
    epsilon: float = 0.1,
    ucb_c: float = 2.0,
    seed: int = 42,
) -> ModelResult:
    """K-armed bandit: each round, pick one of K arms (e.g. K trading
    strategies / ad variants / A-B test arms) with unknown, fixed reward
    probability, and try to maximize cumulative reward. Compares
    epsilon-greedy, UCB (Upper Confidence Bound) and Thompson Sampling —
    the three classic exploration/exploitation strategies — via cumulative
    regret (gap versus always picking the best arm)."""
    rng = np.random.default_rng(seed)
    true_probs = rng.uniform(0.1, 0.9, n_arms)
    best_prob = true_probs.max()

    counts = np.zeros(n_arms)
    sums = np.zeros(n_arms)
    successes = np.ones(n_arms)  # Beta prior alpha (Thompson Sampling only)
    failures = np.ones(n_arms)  # Beta prior beta (Thompson Sampling only)

    rewards, regrets, chosen_arms = [], [], []
    cumulative_regret = 0.0

    for t in range(1, n_rounds + 1):
        if strategy == "UCB":
            if (counts == 0).any():
                arm = int(np.where(counts == 0)[0][0])
            else:
                ucb_values = sums / counts + ucb_c * np.sqrt(np.log(t) / counts)
                arm = int(np.argmax(ucb_values))
        elif strategy == "Thompson Sampling":
            samples = rng.beta(successes, failures)
            arm = int(np.argmax(samples))
        else:  # Epsilon-Greedy
            if rng.random() < epsilon or (counts == 0).any():
                arm = int(rng.integers(0, n_arms)) if not (counts == 0).any() else int(np.where(counts == 0)[0][0])
            else:
                arm = int(np.argmax(sums / counts))

        reward = float(rng.random() < true_probs[arm])
        counts[arm] += 1
        sums[arm] += reward
        if reward > 0:
            successes[arm] += 1
        else:
            failures[arm] += 1

        cumulative_regret += best_prob - true_probs[arm]
        rewards.append(reward)
        regrets.append(cumulative_regret)
        chosen_arms.append(arm)

    arm_table = pd.DataFrame(
        {
            "arm": range(n_arms),
            "true_probability": true_probs,
            "times_chosen": counts.astype(int),
            "estimated_probability": np.where(counts > 0, sums / np.maximum(counts, 1), np.nan),
        }
    ).set_index("arm")

    fig_regret = go.Figure(go.Scatter(y=regrets, mode="lines"))
    fig_regret.update_layout(title=f"Cumulative regret — {strategy}", xaxis_title="Round", yaxis_title="Cumulative regret")

    window = max(n_rounds // 20, 1)
    rolling_reward = np.convolve(rewards, np.ones(window) / window, mode="valid")
    fig_reward = go.Figure(go.Scatter(y=rolling_reward, mode="lines"))
    fig_reward.update_layout(title=f"Rolling average reward — {strategy}", xaxis_title="Round", yaxis_title=f"Reward (moving avg, window={window})")

    fig_arms = go.Figure(go.Bar(x=[f"Arm {i}" for i in range(n_arms)], y=counts))
    fig_arms.update_layout(title="Times each arm was chosen")

    return ModelResult(
        title=f"Multi-Armed Bandit — {strategy}",
        summary_text=(
            f"{n_arms}-armed Bernoulli bandit, {n_rounds} rounds, true reward probabilities randomly drawn "
            f"(unknown to the agent). Best arm has true probability {best_prob:.3f}. Final cumulative regret "
            f"(reward lost vs. always picking the best arm) = {cumulative_regret:.2f}."
        ),
        coef_table=arm_table,
        stats={
            "Final cumulative regret": float(cumulative_regret),
            "Total reward": float(sum(rewards)),
            "Best arm true probability": float(best_prob),
            "N rounds": n_rounds,
        },
        fitted_model=None,
        plots={"Cumulative regret": fig_regret, "Rolling avg reward": fig_reward, "Arm selection counts": fig_arms},
        is_custom_implementation=True,
    )
