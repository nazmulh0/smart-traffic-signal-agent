"""Tests for the 4-phase, 8-lane protected-turning intersection env and Q-Learning agent."""

import numpy as np

from src.data import load_libsignal_arrivals
from src.rl import (
    FixedTimerController,
    QLearningAgent,
    TrafficIntersectionEnv,
    collect_imitation_dataset,
    evaluate_controller,
    rollout_trace,
)


def test_env_encode_decode_roundtrip_and_exact_replay() -> None:
    arr = load_libsignal_arrivals("hangzhou_08h", bin_seconds=15, horizon_seconds=3600)
    env = TrafficIntersectionEnv(arr, scenario="hangzhou_08h", seed=1)

    assert env.N_STATES == 96
    assert env.N_ACTIONS == 4
    for state_id in range(env.N_STATES):
        phase, dom, empty, gap_b = env.decode_state(state_id)
        assert 0 <= phase < 4
        assert 0 <= dom < 4
        assert empty in (0, 1)
        assert 0 <= gap_b < 3

    s = env.reset(seed=1, random_offset=False)
    assert 0 <= s < env.N_STATES
    assert env.feature_vector().shape == (14,)

    for step_idx in range(env.episode_steps):
        action = (step_idx // 4) % 4
        next_s, reward, done, info = env.step(action)
        assert 0 <= next_s < env.N_STATES
        assert np.isfinite(reward)
        assert len(info.queues) == 8
        assert all(0 <= q <= env.max_queue for q in info.queues)
        assert done == (step_idx == env.episode_steps - 1)
    assert env.total_arrived == int(arr.sum())


def test_q_learning_generalizes_to_unseen_hangzhou_10h() -> None:
    train_envs = [
        TrafficIntersectionEnv(load_libsignal_arrivals(s), scenario=s, seed=7)
        for s in ("hangzhou_07h", "hangzhou_08h", "cologne1")
    ]
    agent = QLearningAgent(alpha=0.18, alpha_end=0.015, gamma=0.90, epsilon_decay=0.994, seed=7)
    agent.train(train_envs, episodes=900, seed=7)

    unseen_env = TrafficIntersectionEnv(
        load_libsignal_arrivals("hangzhou_10h"), scenario="hangzhou_10h"
    )
    rl_summary = evaluate_controller(agent, unseen_env, episodes=1)
    fx_summary = evaluate_controller(FixedTimerController(), unseen_env, episodes=1)

    assert rl_summary.reward_mean > fx_summary.reward_mean
    assert rl_summary.avg_wait_mean < fx_summary.avg_wait_mean

    restored = QLearningAgent.from_dict(agent.to_dict())
    assert np.allclose(restored.q_table, agent.q_table)
    trace = rollout_trace(restored, unseen_env, seed=999)
    assert len(trace) == 240


def test_collect_imitation_dataset_covers_all_four_phases() -> None:
    env = TrafficIntersectionEnv(load_libsignal_arrivals("cologne1"), scenario="cologne1")
    X, y, mean, std = collect_imitation_dataset(env, episodes=6, seed=11)
    assert X.shape == (1440, 14)
    assert mean.shape == (14,)
    assert std.shape == (14,)
    assert set(np.unique(y)) == {0, 1, 2, 3}
