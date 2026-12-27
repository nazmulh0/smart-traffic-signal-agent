"""From-scratch tabular Q-Learning agent for 4-phase protected traffic signal control."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.rl.env import TrafficIntersectionEnv


class QLearningAgent:
    """Epsilon-greedy tabular Q-Learning: State -> Action -> Reward -> New State."""

    def __init__(
        self,
        n_states: int = TrafficIntersectionEnv.N_STATES,
        n_actions: int = TrafficIntersectionEnv.N_ACTIONS,
        alpha: float = 0.18,
        alpha_end: float = 0.015,
        gamma: float = 0.90,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.02,
        epsilon_decay: float = 0.996,
        seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.alpha_start = alpha
        self.alpha_end = alpha_end
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.rng = np.random.default_rng(seed)

        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)
        self.visit_counts = np.zeros((n_states, n_actions), dtype=np.int64)
        self.episode_rewards_: list[float] = []
        self.episode_avg_waits_: list[float] = []
        self.epsilon_history_: list[float] = []

    def select_action(
        self,
        state: int,
        current_phase: int,
        greedy: bool = False,
        can_switch: bool = True,
    ) -> int:
        """Select a protected phase action with min-green action masking."""
        if not can_switch:
            return current_phase
        if not greedy and float(self.rng.random()) < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q_vals = self.q_table[state]
        max_q = float(np.max(q_vals))
        best = np.flatnonzero(np.isclose(q_vals, max_q, atol=1e-12))
        return int(best[0]) if greedy else int(self.rng.choice(best))

    def act(self, env: TrafficIntersectionEnv) -> int:
        """Greedy policy interface matching baseline controllers during evaluation."""
        return self.select_action(
            env.encode_state(),
            current_phase=env.phase,
            greedy=True,
            can_switch=env.can_switch(),
        )

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Apply the standard off-policy TD(0) Q-Learning update."""
        self.visit_counts[state, action] += 1
        target = reward if done else reward + self.gamma * float(np.max(self.q_table[next_state]))
        self.q_table[state, action] += self.alpha * (target - self.q_table[state, action])

    def train(
        self,
        envs: TrafficIntersectionEnv | list[TrafficIntersectionEnv],
        episodes: int = 1800,
        seed: int = 42,
    ) -> QLearningAgent:
        """Train across real 8-lane arrival streams with cyclic offset randomization."""
        env_list = envs if isinstance(envs, list) else [envs]
        self.rng = np.random.default_rng(seed)
        self.epsilon = self.epsilon_start
        self.alpha = self.alpha_start
        self.episode_rewards_ = []
        self.episode_avg_waits_ = []
        self.epsilon_history_ = []

        for ep in range(episodes):
            frac = ep / max(episodes - 1, 1)
            self.alpha = self.alpha_start + frac * (self.alpha_end - self.alpha_start)
            env = env_list[ep % len(env_list)]
            state = env.reset(seed=seed + ep, random_offset=True)
            ep_reward = 0.0
            done = False
            while not done:
                allowed = env.can_switch()
                action = self.select_action(
                    state, current_phase=env.phase, greedy=False, can_switch=allowed
                )
                next_state, reward, done, _ = env.step(action)
                if allowed:
                    self.update(state, action, reward, next_state, done)
                state = next_state
                ep_reward += reward

            self.episode_rewards_.append(ep_reward)
            self.episode_avg_waits_.append(env.avg_wait_steps())
            self.epsilon_history_.append(self.epsilon)
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialize Q-table and learning history to JSON-compatible dictionary."""
        return {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "alpha_start": self.alpha_start,
            "alpha_end": self.alpha_end,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "epsilon": self.epsilon,
            "q_table": self.q_table.tolist(),
            "visit_counts": self.visit_counts.tolist(),
            "episode_rewards": self.episode_rewards_,
            "episode_avg_waits": self.episode_avg_waits_,
            "epsilon_history": self.epsilon_history_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QLearningAgent:
        """Restore a trained QLearningAgent from a dictionary."""
        agent = cls(
            n_states=int(data["n_states"]),
            n_actions=int(data["n_actions"]),
            alpha=float(data.get("alpha_start", data["alpha"])),
            alpha_end=float(data.get("alpha_end", 0.015)),
            gamma=float(data["gamma"]),
            epsilon_start=float(data["epsilon_start"]),
            epsilon_end=float(data["epsilon_end"]),
            epsilon_decay=float(data["epsilon_decay"]),
        )
        agent.alpha = float(data["alpha"])
        agent.epsilon = float(data["epsilon"])
        agent.q_table = np.asarray(data["q_table"], dtype=np.float64)
        agent.visit_counts = np.asarray(
            data.get("visit_counts", np.zeros_like(agent.q_table)), dtype=np.int64
        )
        agent.episode_rewards_ = [float(x) for x in data["episode_rewards"]]
        agent.episode_avg_waits_ = [float(x) for x in data["episode_avg_waits"]]
        agent.epsilon_history_ = [float(x) for x in data["epsilon_history"]]
        return agent
