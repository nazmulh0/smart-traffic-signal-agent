"""Four-way traffic intersection environment replaying real LibSignal vehicle arrival streams."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_KEEP = 0
ACTION_SWITCH = 1
PHASE_NS_GREEN = 0
PHASE_EW_GREEN = 1
LANE_NAMES = ("North", "South", "East", "West")


@dataclass(frozen=True)
class StepInfo:
    """Telemetry recorded at each discrete 15-second simulation tick."""

    tick: int
    total_queue: int
    served: int
    arrived: int
    overflow: int
    switched: bool
    queues: tuple[int, int, int, int]
    phase: int
    arrival_rate: float


class TrafficIntersectionEnv:
    """Single 4-way intersection driven by real (T, 4) [N, S, E, W] vehicle arrival counts."""

    N_QUEUE_BUCKETS = 5
    N_PHASES = 2
    N_STATES = N_QUEUE_BUCKETS * N_QUEUE_BUCKETS * N_PHASES
    N_ACTIONS = 2

    def __init__(
        self,
        arrival_matrix: np.ndarray,
        scenario: str = "hangzhou_08h",
        max_queue: int = 35,
        service_rate: int = 6,
        clearance_loss: int = 2,
        min_green: int = 2,
        switch_penalty: float = 1.0,
        seed: int = 42,
    ) -> None:
        arr = np.asarray(arrival_matrix, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"arrival_matrix must have shape (T, 4), got {arr.shape}")
        self.base_arrivals = arr
        self.arrivals = arr
        self.episode_steps = int(arr.shape[0])
        self.scenario = scenario
        self.max_queue = max_queue
        self.service_rate = service_rate
        self.clearance_loss = clearance_loss
        self.min_green = min_green
        self.switch_penalty = switch_penalty
        self.rng = np.random.default_rng(seed)

        self.queues = np.zeros(4, dtype=np.int64)
        self.phase = PHASE_NS_GREEN
        self.hold_steps = 0
        self.step_count = 0
        self.last_arrival_rate = 0.0
        self.last_served = 0
        self.total_waiting_vehicle_steps = 0
        self.total_served = 0
        self.total_arrived = 0
        self.total_overflow = 0
        self.total_switches = 0
        self.peak_queue = 0

    @staticmethod
    def _bucket_queue(count: int) -> int:
        if count <= 0:
            return 0
        if count <= 6:
            return 1
        if count <= 14:
            return 2
        if count <= 26:
            return 3
        return 4

    def can_switch(self) -> bool:
        """Return True once the minimum green duration has elapsed."""
        return self.hold_steps >= self.min_green

    def encode_state(self) -> int:
        """Encode (ns_bucket, ew_bucket, phase) into a compact state ID for Q-Learning."""
        ns_b = self._bucket_queue(int(self.queues[0] + self.queues[1]))
        ew_b = self._bucket_queue(int(self.queues[2] + self.queues[3]))
        return (ns_b * self.N_QUEUE_BUCKETS + ew_b) * self.N_PHASES + self.phase

    @classmethod
    def decode_state(cls, state_id: int) -> tuple[int, int, int]:
        """Decode discrete state ID back into (ns_bucket, ew_bucket, phase)."""
        phase = state_id % cls.N_PHASES
        rem = state_id // cls.N_PHASES
        ew_b = rem % cls.N_QUEUE_BUCKETS
        ns_b = rem // cls.N_QUEUE_BUCKETS
        return ns_b, ew_b, phase

    def feature_vector(self) -> np.ndarray:
        """Return continuous state features for supervised controllers (DT, Perceptron, MLP)."""
        n, s, e, w = (float(q) for q in self.queues)
        ns_load = n + s
        ew_load = e + w
        return np.array(
            [
                n,
                s,
                e,
                w,
                ns_load,
                ew_load,
                ns_load - ew_load,
                float(self.phase),
                float(self.hold_steps),
                float(self.last_arrival_rate),
            ],
            dtype=np.float64,
        )

    def reset(self, seed: int | None = None, random_offset: bool = False) -> int:
        """Reset intersection state; optionally rotate the real arrival stream during training."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if random_offset:
            offset = int(self.rng.integers(0, self.episode_steps))
            self.arrivals = np.roll(self.base_arrivals, shift=-offset, axis=0)
            self.queues = self.rng.integers(0, 6, size=4, dtype=np.int64)
            self.phase = int(self.rng.integers(0, 2))
        else:
            self.arrivals = self.base_arrivals
            self.queues = np.zeros(4, dtype=np.int64)
            self.phase = PHASE_NS_GREEN

        self.hold_steps = 0
        self.step_count = 0
        self.last_arrival_rate = 0.0
        self.last_served = 0
        self.total_waiting_vehicle_steps = 0
        self.total_served = 0
        self.total_arrived = 0
        self.total_overflow = 0
        self.total_switches = 0
        self.peak_queue = int(self.queues.sum())
        return self.encode_state()

    def step(self, action: int) -> tuple[int, float, bool, StepInfo]:
        """Advance one 15-second tick: apply action -> discharge -> real arrivals -> reward."""
        if action not in (ACTION_KEEP, ACTION_SWITCH):
            raise ValueError(f"Invalid action {action}. Expected 0 (Keep) or 1 (Switch).")

        tick = self.step_count
        arrivals = self.arrivals[tick]
        self.last_arrival_rate = float(arrivals.mean())

        switched = False
        if action == ACTION_SWITCH and self.hold_steps >= self.min_green:
            self.phase = 1 - self.phase
            self.hold_steps = 0
            switched = True
            self.total_switches += 1
        else:
            self.hold_steps += 1

        # Switching consumes yellow/all-red clearance time, lowering discharge capacity.
        eff_rate = (
            max(0, self.service_rate - self.clearance_loss) if switched else self.service_rate
        )
        green_lanes = (0, 1) if self.phase == PHASE_NS_GREEN else (2, 3)

        served = 0
        for lane in green_lanes:
            depart = min(int(self.queues[lane]), eff_rate)
            self.queues[lane] -= depart
            served += depart

        overflow = 0
        for lane in range(4):
            new_q = int(self.queues[lane] + arrivals[lane])
            if new_q > self.max_queue:
                overflow += new_q - self.max_queue
                self.queues[lane] = self.max_queue
            else:
                self.queues[lane] = new_q

        total_q = int(self.queues.sum())
        ns_load = int(self.queues[0] + self.queues[1])
        ew_load = int(self.queues[2] + self.queues[3])
        imbalance = abs(ns_load - ew_load)

        self.step_count += 1
        self.last_served = served
        self.total_waiting_vehicle_steps += total_q
        self.total_served += served
        self.total_arrived += int(arrivals.sum())
        self.total_overflow += overflow
        self.peak_queue = max(self.peak_queue, total_q)

        reward = -float(
            total_q + 0.35 * imbalance + 3.0 * overflow + (self.switch_penalty if switched else 0.0)
        )
        done = self.step_count >= self.episode_steps

        info = StepInfo(
            tick=tick,
            total_queue=total_q,
            served=served,
            arrived=int(arrivals.sum()),
            overflow=overflow,
            switched=switched,
            queues=(
                int(self.queues[0]),
                int(self.queues[1]),
                int(self.queues[2]),
                int(self.queues[3]),
            ),
            phase=self.phase,
            arrival_rate=self.last_arrival_rate,
        )
        return self.encode_state(), reward, done, info

    def avg_wait_steps(self) -> float:
        """Mean waiting time in 15-second steps/vehicle via Little's Law."""
        denom = max(self.total_served + int(self.queues.sum()), 1)
        return float(self.total_waiting_vehicle_steps / denom)
