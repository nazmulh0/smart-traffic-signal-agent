"""Four-way traffic intersection environment calibrated by UCI 492 hourly profiles."""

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
    """Telemetry recorded at each discrete simulation step."""

    hour: int
    total_queue: int
    served: int
    arrived: int
    overflow: int
    switched: bool
    queues: tuple[int, int, int, int]
    phase: int
    arrival_rate: float


class TrafficIntersectionEnv:
    """Single 4-way intersection with NS/EW green phases and yellow clearance loss."""

    N_QUEUE_BUCKETS = 5
    N_PHASES = 2
    N_STATES = N_QUEUE_BUCKETS * N_QUEUE_BUCKETS * N_PHASES
    N_ACTIONS = 2

    def __init__(
        self,
        hourly_profile: np.ndarray,
        scenario: str = "weekday_rush",
        episode_steps: int = 240,
        max_queue: int = 25,
        service_rate: int = 3,
        clearance_loss: int = 2,
        min_green: int = 2,
        switch_penalty: float = 1.0,
        seed: int = 42,
    ) -> None:
        if hourly_profile.shape != (24,):
            raise ValueError(f"hourly_profile must have shape (24,), got {hourly_profile.shape}")
        self.hourly_profile = np.asarray(hourly_profile, dtype=np.float64)
        self.scenario = scenario
        self.episode_steps = episode_steps
        self.max_queue = max_queue
        self.service_rate = 2 if scenario == "rainy_rush" else service_rate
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
        if count <= 4:
            return 1
        if count <= 10:
            return 2
        if count <= 18:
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

    def current_hour(self) -> int:
        return int((self.step_count * 24) // self.episode_steps) % 24

    def _lane_arrival_rates(self, hour: int) -> np.ndarray:
        base_demand = float(self.hourly_profile[hour])
        # Scale empirical UCI curve into realistic single-intersection per-lane Poisson rates.
        # Keep peak utilization below saturation (~0.75-0.85) so smart control can drain queues.
        if self.scenario == "weekday_rush":
            mean_rate = 0.20 + 0.90 * base_demand
            # Directional asymmetry models morning inbound & evening outbound Dhaka-style waves.
            if 6 <= hour <= 11:
                weights = np.array([1.65, 1.45, 0.45, 0.45])
            elif 16 <= hour <= 21:
                weights = np.array([0.45, 0.45, 1.65, 1.45])
            else:
                weights = np.array([1.0, 1.0, 1.0, 1.0])
        elif self.scenario == "rainy_rush":
            mean_rate = 0.16 + 0.64 * base_demand
            if 7 <= hour <= 12:
                weights = np.array([1.50, 1.35, 0.55, 0.60])
            elif 16 <= hour <= 21:
                weights = np.array([0.55, 0.60, 1.50, 1.35])
            else:
                weights = np.array([1.0, 1.0, 1.0, 1.0])
        elif self.scenario == "weekend":
            mean_rate = 0.14 + 0.72 * base_demand
            weights = np.array([1.15, 0.95, 1.05, 0.85])
        else:
            mean_rate = 0.18 + 0.82 * base_demand
            weights = np.array([1.15, 1.05, 0.95, 0.85])

        return np.clip(mean_rate * weights, 0.02, 2.2)

    def reset(self, seed: int | None = None) -> int:
        """Reset queues, phase, and counters for a new episode."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.queues = self.rng.integers(0, 4, size=4, dtype=np.int64)
        self.phase = int(self.rng.integers(0, 2))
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
        """Advance simulation by one tick: apply action -> discharge -> arrivals -> reward."""
        if action not in (ACTION_KEEP, ACTION_SWITCH):
            raise ValueError(f"Invalid action {action}. Expected 0 (Keep) or 1 (Switch).")

        hour = self.current_hour()
        rates = self._lane_arrival_rates(hour)
        self.last_arrival_rate = float(rates.mean())

        switched = False
        if action == ACTION_SWITCH and self.hold_steps >= self.min_green:
            self.phase = 1 - self.phase
            self.hold_steps = 0
            switched = True
            self.total_switches += 1
        else:
            self.hold_steps += 1

        # Switching consumes clearance time (yellow + all-red), lowering discharge capacity.
        eff_rate = (
            max(0, self.service_rate - self.clearance_loss) if switched else self.service_rate
        )
        green_lanes = (0, 1) if self.phase == PHASE_NS_GREEN else (2, 3)

        served = 0
        for lane in green_lanes:
            depart = min(int(self.queues[lane]), eff_rate)
            self.queues[lane] -= depart
            served += depart

        arrivals = self.rng.poisson(rates).astype(np.int64)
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

        # Negative reward penalizes total delay, queue imbalance, overflow, and excessive switching.
        reward = -float(
            total_q + 0.35 * imbalance + 3.0 * overflow + (self.switch_penalty if switched else 0.0)
        )
        done = self.step_count >= self.episode_steps

        info = StepInfo(
            hour=hour,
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
        """Mean waiting time (in steps/vehicle) estimated via Little's Law."""
        denom = max(self.total_served + int(self.queues.sum()), 1)
        return float(self.total_waiting_vehicle_steps / denom)
