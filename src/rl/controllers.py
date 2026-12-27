"""Baseline 4-phase signal controllers and real-stream policy evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.models import MLP, DecisionTree, Perceptron
from src.rl.env import StepInfo, TrafficIntersectionEnv


class SignalController(Protocol):
    """Common interface for all 4-phase traffic signal control policies."""

    def act(self, env: TrafficIntersectionEnv) -> int: ...


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated performance metrics across evaluation episodes."""

    avg_wait_mean: float
    avg_wait_std: float
    reward_mean: float
    reward_std: float
    throughput_mean: float
    peak_queue_mean: float
    overflow_mean: float
    switches_mean: float


class FixedTimerController:
    """Realistic 4-phase fixed-cycle timer (straight 5 ticks, protected turn 2 ticks)."""

    def __init__(self, straight_steps: int = 5, turn_steps: int = 2) -> None:
        self.durations = (straight_steps, turn_steps, straight_steps, turn_steps)

    def act(self, env: TrafficIntersectionEnv) -> int:
        if env.hold_steps >= self.durations[env.phase]:
            return (env.phase + 1) % env.N_PHASES
        return env.phase


class SupervisedController:
    """Wraps a trained 4-class Decision Tree, Perceptron, or MLP phase selector."""

    def __init__(
        self, model: DecisionTree | Perceptron | MLP, mean: np.ndarray, std: np.ndarray
    ) -> None:
        self.model = model
        self.mean = mean
        self.std = std

    def act(self, env: TrafficIntersectionEnv) -> int:
        if not env.can_switch():
            return env.phase
        features = env.feature_vector()
        x_norm = ((features - self.mean) / self.std)[None, :]
        return int(self.model.predict(x_norm)[0])


def max_pressure_label(env: TrafficIntersectionEnv, margin: int = 3) -> int:
    """Queue-pressure teacher selecting the highest-load protected phase."""
    if not env.can_switch():
        return env.phase
    loads = env.phase_loads()
    current_load = loads[env.phase]
    best_phase = int(np.argmax(loads))
    if best_phase != env.phase and (
        loads[best_phase] > current_load + margin or (current_load == 0 and loads[best_phase] > 0)
    ):
        return best_phase
    return env.phase


def collect_imitation_dataset(
    envs: TrafficIntersectionEnv | list[TrafficIntersectionEnv],
    episodes: int = 60,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect 14-feature states and 4-phase max-pressure labels for supervised baselines."""
    env_list = envs if isinstance(envs, list) else [envs]
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for ep in range(episodes):
        env = env_list[ep % len(env_list)]
        env.reset(seed=seed + ep, random_offset=True)
        done = False
        while not done:
            xs.append(env.feature_vector())
            teacher_action = max_pressure_label(env, margin=3)
            ys.append(teacher_action)
            step_action = (
                int(rng.integers(0, env.N_ACTIONS)) if rng.random() < 0.35 else teacher_action
            )
            _, _, done, _ = env.step(step_action)

    X_raw = np.vstack(xs)
    y = np.asarray(ys, dtype=np.int64)
    mean = X_raw.mean(axis=0)
    std = np.where(X_raw.std(axis=0) < 1e-8, 1.0, X_raw.std(axis=0))
    return (X_raw - mean) / std, y, mean, std


def evaluate_controller(
    controller: SignalController,
    env: TrafficIntersectionEnv,
    episodes: int = 1,
    base_seed: int = 500,
    random_offset: bool = False,
) -> EvaluationSummary:
    """Evaluate a controller deterministically (exact replay) or with rotated offsets."""
    waits: list[float] = []
    rewards: list[float] = []
    throughputs: list[float] = []
    peaks: list[float] = []
    overflows: list[float] = []
    switches: list[float] = []

    for ep in range(episodes):
        env.reset(seed=base_seed + ep, random_offset=random_offset)
        ep_reward = 0.0
        done = False
        while not done:
            action = controller.act(env)
            _, reward, done, _ = env.step(action)
            ep_reward += reward
        waits.append(env.avg_wait_steps())
        rewards.append(ep_reward)
        throughputs.append(float(env.total_served))
        peaks.append(float(env.peak_queue))
        overflows.append(float(env.total_overflow))
        switches.append(float(env.total_switches))

    return EvaluationSummary(
        avg_wait_mean=float(np.mean(waits)),
        avg_wait_std=float(np.std(waits)),
        reward_mean=float(np.mean(rewards)),
        reward_std=float(np.std(rewards)),
        throughput_mean=float(np.mean(throughputs)),
        peak_queue_mean=float(np.mean(peaks)),
        overflow_mean=float(np.mean(overflows)),
        switches_mean=float(np.mean(switches)),
    )


def rollout_trace(
    controller: SignalController, env: TrafficIntersectionEnv, seed: int = 999
) -> list[StepInfo]:
    """Run one exact real-stream episode and return step-by-step telemetry."""
    env.reset(seed=seed, random_offset=False)
    trace: list[StepInfo] = []
    done = False
    while not done:
        action = controller.act(env)
        _, _, done, info = env.step(action)
        trace.append(info)
    return trace
