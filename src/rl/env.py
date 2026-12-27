"""Four-phase, 8-lane intersection environment with protected straight and turning movements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASE_NS_STRAIGHT = 0
PHASE_NS_TURN = 1
PHASE_EW_STRAIGHT = 2
PHASE_EW_TURN = 3

PHASE_NAMES = ("NS-Straight", "NS-Turn", "EW-Straight", "EW-Turn")
PHASE_LANES: tuple[tuple[int, int], ...] = (
    (0, 2),  # N-Straight, S-Straight
    (1, 3),  # N-Turn, S-Turn
    (4, 6),  # E-Straight, W-Straight
    (5, 7),  # E-Turn, W-Turn
)


@dataclass(frozen=True)
class StepInfo:
    """Telemetry recorded at each discrete 15-second simulation tick."""

    tick: int
    total_queue: int
    served: int
    arrived: int
    overflow: int
    switched: bool
    queues: tuple[int, int, int, int, int, int, int, int]
    phase: int
    arrival_rate: float


class TrafficIntersectionEnv:
    """4-way intersection with 8 queues (N/S/E/W x Straight/Turn) and 4 protected phases."""

    N_PHASES = 4
    N_EMPTY = 2
    N_GAP_BUCKETS = 3
    N_STATES = N_PHASES * N_PHASES * N_EMPTY * N_GAP_BUCKETS  # 96 rank-gap states
    N_ACTIONS = 4

    def __init__(
        self,
        arrival_matrix: np.ndarray,
        scenario: str = "hangzhou_08h",
        max_queue: int = 25,
        service_rate_straight: int = 8,
        service_rate_turn: int = 5,
        clearance_loss_straight: int = 2,
        clearance_loss_turn: int = 1,
        min_green: int = 2,
        switch_penalty: float = 1.2,
        seed: int = 42,
    ) -> None:
        arr = np.asarray(arrival_matrix, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 8:
            raise ValueError(f"arrival_matrix must have shape (T, 8), got {arr.shape}")
        self.base_arrivals = arr
        self.arrivals = arr
        self.episode_steps = int(arr.shape[0])
        self.scenario = scenario
        self.max_queue = max_queue
        self.service_rate_straight = service_rate_straight
        self.service_rate_turn = service_rate_turn
        self.clearance_loss_straight = clearance_loss_straight
        self.clearance_loss_turn = clearance_loss_turn
        self.min_green = min_green
        self.switch_penalty = switch_penalty
        self.rng = np.random.default_rng(seed)

        self.queues = np.zeros(8, dtype=np.int64)
        self.phase = PHASE_NS_STRAIGHT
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

    def phase_loads(self) -> tuple[int, int, int, int]:
        """Return total waiting vehicles for each protected signal phase group."""
        q = self.queues
        return (int(q[0] + q[2]), int(q[1] + q[3]), int(q[4] + q[6]), int(q[5] + q[7]))

    def can_switch(self) -> bool:
        """Return True once the minimum green duration has elapsed."""
        return self.hold_steps >= self.min_green

    def encode_state(self) -> int:
        """Encode (phase, dominant_phase, current_empty, gap_bucket) into 96 states.

        Using the argmax phase and relative queue gap avoids blindness when queues grow large.
        """
        loads = self.phase_loads()
        dom = int(np.argmax(loads))
        cur = loads[self.phase]
        empty = 1 if cur <= 1 else 0
        gap = loads[dom] - cur
        gap_b = 0 if gap <= 2 else (1 if gap <= 6 else 2)
        return ((self.phase * self.N_PHASES + dom) * self.N_EMPTY + empty) * (
            self.N_GAP_BUCKETS
        ) + gap_b

    @classmethod
    def decode_state(cls, state_id: int) -> tuple[int, int, int, int]:
        """Decode discrete state ID into (phase, dominant_phase, current_empty, gap_bucket)."""
        gap_b = state_id % cls.N_GAP_BUCKETS
        rem = state_id // cls.N_GAP_BUCKETS
        empty = rem % cls.N_EMPTY
        rem //= cls.N_EMPTY
        dom = rem % cls.N_PHASES
        phase = rem // cls.N_PHASES
        return phase, dom, empty, gap_b

    def feature_vector(self) -> np.ndarray:
        """Return 14 continuous features for supervised controllers (DT, Perceptron, MLP)."""
        ns_s, ns_t, ew_s, ew_t = self.phase_loads()
        return np.array(
            [
                *[float(x) for x in self.queues],
                float(ns_s),
                float(ns_t),
                float(ew_s),
                float(ew_t),
                float(self.phase),
                float(self.hold_steps),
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
            self.queues = self.rng.integers(0, 4, size=8, dtype=np.int64)
            self.phase = int(self.rng.integers(0, self.N_PHASES))
        else:
            self.arrivals = self.base_arrivals
            self.queues = np.zeros(8, dtype=np.int64)
            self.phase = PHASE_NS_STRAIGHT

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
        """Advance one 15-second tick: apply phase action -> discharge -> arrivals -> reward."""
        if action not in (0, 1, 2, 3):
            raise ValueError(f"Invalid action {action}. Expected phase in {{0, 1, 2, 3}}.")

        tick = self.step_count
        arrivals = self.arrivals[tick]
        self.last_arrival_rate = float(arrivals.mean())

        switched = False
        if action != self.phase and self.hold_steps >= self.min_green:
            self.phase = action
            self.hold_steps = 0
            switched = True
            self.total_switches += 1
        else:
            self.hold_steps += 1

        is_turn_phase = self.phase in (PHASE_NS_TURN, PHASE_EW_TURN)
        base_rate = self.service_rate_turn if is_turn_phase else self.service_rate_straight
        loss = self.clearance_loss_turn if is_turn_phase else self.clearance_loss_straight
        eff_rate = max(0, base_rate - loss) if switched else base_rate

        served = 0
        for lane in PHASE_LANES[self.phase]:
            depart = min(int(self.queues[lane]), eff_rate)
            self.queues[lane] -= depart
            served += depart

        overflow = 0
        for lane in range(8):
            new_q = int(self.queues[lane] + arrivals[lane])
            if new_q > self.max_queue:
                overflow += new_q - self.max_queue
                self.queues[lane] = self.max_queue
            else:
                self.queues[lane] = new_q

        total_q = int(self.queues.sum())
        loads = self.phase_loads()
        imbalance = float(max(loads) - min(loads))

        self.step_count += 1
        self.last_served = served
        self.total_waiting_vehicle_steps += total_q
        self.total_served += served
        self.total_arrived += int(arrivals.sum())
        self.total_overflow += overflow
        self.peak_queue = max(self.peak_queue, total_q)

        reward = -float(
            total_q + 0.30 * imbalance + 3.0 * overflow + (self.switch_penalty if switched else 0.0)
        )
        done = self.step_count >= self.episode_steps

        info = StepInfo(
            tick=tick,
            total_queue=total_q,
            served=served,
            arrived=int(arrivals.sum()),
            overflow=overflow,
            switched=switched,
            queues=tuple(int(x) for x in self.queues),  # type: ignore[arg-type]
            phase=self.phase,
            arrival_rate=self.last_arrival_rate,
        )
        return self.encode_state(), reward, done, info

    def avg_wait_steps(self) -> float:
        """Mean waiting time in 15-second steps/vehicle via Little's Law."""
        denom = max(self.total_served + int(self.queues.sum()), 1)
        return float(self.total_waiting_vehicle_steps / denom)
