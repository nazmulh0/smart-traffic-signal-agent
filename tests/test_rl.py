"""Tests for the 4-way intersection environment, Q-Learning agent, and controllers."""

import numpy as np

from src.rl import (
    ACTION_KEEP,
    ACTION_SWITCH,
    FixedTimerController,
    QLearningAgent,
    TrafficIntersectionEnv,
    collect_imitation_dataset,
    evaluate_controller,
    rollout_trace,
)


def _rush_profile() -> np.ndarray:
    hours = np.arange(24)
    morning = np.exp(-0.5 * ((hours - 8) / 2.2) ** 2)
    evening = np.exp(-0.5 * ((hours - 18) / 2.5) ** 2)
    return np.clip(0.15 + 0.85 * np.maximum(morning, evening), 0.05, 1.0)


def test_env_encode_decode_roundtrip_and_bounds() -> None:
    env = TrafficIntersectionEnv(_rush_profile(), scenario="weekday_rush", episode_steps=48, seed=1)
    for state_id in range(env.N_STATES):
        ns_b, ew_b, phase = env.decode_state(state_id)
        assert 0 <= ns_b < env.N_QUEUE_BUCKETS
        assert 0 <= ew_b < env.N_QUEUE_BUCKETS
        assert phase in (0, 1)

    s = env.reset(seed=1)
    assert 0 <= s < env.N_STATES
    assert env.feature_vector().shape == (10,)

    for step_idx in range(48):
        action = ACTION_SWITCH if step_idx % 4 == 0 else ACTION_KEEP
        next_s, reward, done, info = env.step(action)
        assert 0 <= next_s < env.N_STATES
        assert np.isfinite(reward)
        assert all(0 <= q <= env.max_queue for q in info.queues)
        assert done == (step_idx == 47)


def test_q_learning_improves_over_fixed_timer_and_serializes() -> None:
    profile = _rush_profile()
    train_env = TrafficIntersectionEnv(profile, scenario="weekday_rush", episode_steps=120, seed=7)
    agent = QLearningAgent(alpha=0.20, alpha_end=0.02, gamma=0.90, epsilon_decay=0.985, seed=7)
    agent.train(train_env, episodes=300, seed=7)

    eval_env_rl = TrafficIntersectionEnv(profile, scenario="weekday_rush", episode_steps=120)
    eval_env_fx = TrafficIntersectionEnv(profile, scenario="weekday_rush", episode_steps=120)

    rl_summary = evaluate_controller(agent, eval_env_rl, episodes=10, base_seed=500)
    fx_summary = evaluate_controller(FixedTimerController(cycle_steps=6), eval_env_fx, episodes=10)

    assert rl_summary.reward_mean > fx_summary.reward_mean
    assert rl_summary.avg_wait_mean < fx_summary.avg_wait_mean

    restored = QLearningAgent.from_dict(agent.to_dict())
    assert np.allclose(restored.q_table, agent.q_table)
    trace = rollout_trace(restored, eval_env_rl, seed=999)
    assert len(trace) == 120


def test_collect_imitation_dataset_contains_both_actions() -> None:
    env = TrafficIntersectionEnv(_rush_profile(), scenario="weekday_rush", episode_steps=60, seed=3)
    X, y, mean, std = collect_imitation_dataset(env, episodes=8, seed=11)
    assert X.shape[0] == 480
    assert X.shape[1] == 10
    assert mean.shape == (10,)
    assert std.shape == (10,)
    assert set(np.unique(y)) == {ACTION_KEEP, ACTION_SWITCH}
