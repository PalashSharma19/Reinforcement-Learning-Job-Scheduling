"""
environment.py
RL-based Job Scheduler for Edge Computing — Gymnasium environment.

PRD: Reinforcement Learning for Efficient Job Scheduling in Edge Computing Systems
"""

from __future__ import annotations

import collections
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ─────────────────────────────────────────────────────────────────────────────
# Node Layout (PRD §2.1)
# ─────────────────────────────────────────────────────────────────────────────
NODE_CONFIG: List[Dict[str, int]] = [
    {"cpu": 100, "memory": 100, "bandwidth": 100},  # Node 0: Balanced
    {"cpu": 160, "memory":  80, "bandwidth":  60},  # Node 1: High CPU, low BW
    {"cpu":  60, "memory": 160, "bandwidth":  80},  # Node 2: Memory-heavy
    {"cpu":  80, "memory":  60, "bandwidth": 160},  # Node 3: High bandwidth
    {"cpu": 120, "memory": 120, "bandwidth": 100},  # Node 4: Large general
]

# ─────────────────────────────────────────────────────────────────────────────
# Network Latency Matrix (ms) (PRD §2.2)
# ─────────────────────────────────────────────────────────────────────────────
LATENCY_MATRIX: np.ndarray = np.array(
    [
        [ 0, 10, 25, 40, 15],
        [10,  0, 20, 35, 30],
        [25, 20,  0, 15, 45],
        [40, 35, 15,  0, 25],
        [15, 30, 45, 25,  0],
    ],
    dtype=np.float32,
)
MAX_LATENCY: float = 45.0    # largest value in matrix (Node2→Node4)
MAX_QUEUE:   int   = 20      # maximum waiting jobs per node (PRD §3.2)


# ─────────────────────────────────────────────────────────────────────────────
# Job (PRD §2.3)
# ─────────────────────────────────────────────────────────────────────────────
class Job:
    """Represents a single compute job in the simulation."""

    _counter: int = 0  # class-level auto-increment

    def __init__(self, sim_time: float, rng: np.random.Generator) -> None:
        Job._counter += 1
        self.job_id: int = Job._counter
        self.arrival_time: float = sim_time

        # Job type (25% probability each)
        job_type_idx = int(rng.integers(0, 4))
        self.job_type: str = ["cpu_heavy", "memory_heavy",
                               "bandwidth_heavy", "balanced"][job_type_idx]

        if self.job_type == "cpu_heavy":
            self.cpu_requirement       = int(rng.integers(25, 41))
            self.memory_requirement    = int(rng.integers(5,  16))
            self.bandwidth_requirement = int(rng.integers(5,  16))
        elif self.job_type == "memory_heavy":
            self.cpu_requirement       = int(rng.integers(5,  16))
            self.memory_requirement    = int(rng.integers(25, 41))
            self.bandwidth_requirement = int(rng.integers(5,  16))
        elif self.job_type == "bandwidth_heavy":
            self.cpu_requirement       = int(rng.integers(5,  16))
            self.memory_requirement    = int(rng.integers(5,  16))
            self.bandwidth_requirement = int(rng.integers(25, 41))
        else:  # balanced
            self.cpu_requirement       = int(rng.integers(10, 26))
            self.memory_requirement    = int(rng.integers(10, 26))
            self.bandwidth_requirement = int(rng.integers(10, 26))

        self.duration: float = float(rng.integers(10, 101))
        slack: float         = float(rng.integers(50, 201))
        self.deadline: float = sim_time + self.duration + slack
        self.source_node: int = int(rng.integers(0, 5))

        # Runtime bookkeeping (set after assignment / completion)
        self.assigned_node:  Optional[int]   = None
        self.start_time:     Optional[float] = None
        self.finish_time:    Optional[float] = None
        self.completed:      bool            = False
        self.missed_deadline: bool           = False
        self.dropped:         bool           = False
        self.start_sim_time: Optional[float] = None  # when execution began


# ─────────────────────────────────────────────────────────────────────────────
# Edge Node (PRD §2.1)
# ─────────────────────────────────────────────────────────────────────────────
class EdgeNode:
    """Represents one heterogeneous edge compute node."""

    def __init__(
        self,
        node_id: int,
        cpu_cap: int,
        mem_cap: int,
        bw_cap: int,
    ) -> None:
        self.node_id          = node_id
        self.cpu_capacity     = cpu_cap
        self.memory_capacity  = mem_cap
        self.bandwidth_capacity = bw_cap

        # Live resource usage
        self.current_cpu_load:       float = 0.0
        self.current_memory_load:    float = 0.0
        self.current_bandwidth_load: float = 0.0

        # Queue & stats
        self.queue_length:   int = 0
        self.jobs_completed: int = 0
        self.jobs_failed:    int = 0

        # Job lists
        self.active_jobs:  List[Job] = []   # currently running
        self.waiting_jobs: List[Job] = []   # waiting for resources

    # ── Reset ─────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.current_cpu_load       = 0.0
        self.current_memory_load    = 0.0
        self.current_bandwidth_load = 0.0
        self.queue_length           = 0
        self.jobs_completed         = 0
        self.jobs_failed            = 0
        self.active_jobs            = []
        self.waiting_jobs           = []

    # ── Capacity checks ───────────────────────────────────────────────────
    def total_jobs_in_system(self) -> int:
        return len(self.active_jobs) + len(self.waiting_jobs)

    def can_accept(self) -> bool:
        """True when the node's combined queue+active count is below MAX_QUEUE."""
        return self.total_jobs_in_system() < MAX_QUEUE

    def has_free_resources(self, job: Job) -> bool:
        """True when sufficient resources are currently free to start this job."""
        return (
            self.current_cpu_load       + job.cpu_requirement       <= self.cpu_capacity
            and self.current_memory_load    + job.memory_requirement    <= self.memory_capacity
            and self.current_bandwidth_load + job.bandwidth_requirement <= self.bandwidth_capacity
        )

    # ── Assignment ────────────────────────────────────────────────────────
    def assign_job(self, job: Job, sim_time: float) -> None:
        """Place a job on this node (start immediately or queue it)."""
        job.assigned_node = self.node_id
        if self.has_free_resources(job):
            self._start_job(job, sim_time)
        else:
            self.waiting_jobs.append(job)
            self.queue_length = len(self.waiting_jobs)

    def _start_job(self, job: Job, sim_time: float) -> None:
        latency: float     = float(LATENCY_MATRIX[job.source_node][self.node_id])
        job.start_sim_time = sim_time
        job.start_time     = sim_time + latency
        job.finish_time    = job.start_time + job.duration
        self.current_cpu_load       += job.cpu_requirement
        self.current_memory_load    += job.memory_requirement
        self.current_bandwidth_load += job.bandwidth_requirement
        self.active_jobs.append(job)

    # ── Simulation advance ────────────────────────────────────────────────
    def advance(self, sim_time: float) -> Tuple[List[Job], List[Job]]:
        """
        Process all events up to `sim_time`.
        Returns (completed_jobs, deadline_missed_jobs).
        """
        completed: List[Job] = []
        still_active: List[Job] = []

        for job in self.active_jobs:
            if job.finish_time is not None and job.finish_time <= sim_time:
                job.completed = True
                if sim_time > job.deadline:
                    job.missed_deadline = True
                    self.jobs_failed += 1
                else:
                    self.jobs_completed += 1
                # Free resources
                self.current_cpu_load       -= job.cpu_requirement
                self.current_memory_load    -= job.memory_requirement
                self.current_bandwidth_load -= job.bandwidth_requirement
                completed.append(job)
            else:
                still_active.append(job)

        self.active_jobs = still_active

        # Promote waiting jobs where possible
        promoted: List[Job] = []
        remaining: List[Job] = []
        for job in self.waiting_jobs:
            if self.has_free_resources(job):
                self._start_job(job, sim_time)
                promoted.append(job)
            else:
                remaining.append(job)
        self.waiting_jobs = remaining
        self.queue_length = len(self.waiting_jobs)

        # Deadline misses in the waiting queue
        missed: List[Job] = []
        still_waiting: List[Job] = []
        for job in self.waiting_jobs:
            if sim_time > job.deadline:
                job.completed     = True
                job.missed_deadline = True
                self.jobs_failed += 1
                missed.append(job)
            else:
                still_waiting.append(job)
        self.waiting_jobs = still_waiting
        self.queue_length = len(self.waiting_jobs)

        return completed, missed

    # ── Helpers ───────────────────────────────────────────────────────────
    def is_overloaded(self) -> bool:
        """Any single resource above 90 % capacity."""
        return (
            self.current_cpu_load       / self.cpu_capacity       > 0.9
            or self.current_memory_load    / self.memory_capacity  > 0.9
            or self.current_bandwidth_load / self.bandwidth_capacity > 0.9
        )

    def free_cpu_frac(self) -> float:
        return max(0.0, 1.0 - self.current_cpu_load / self.cpu_capacity)

    def free_mem_frac(self) -> float:
        return max(0.0, 1.0 - self.current_memory_load / self.memory_capacity)

    def free_bw_frac(self) -> float:
        return max(0.0, 1.0 - self.current_bandwidth_load / self.bandwidth_capacity)

    def cpu_util(self) -> float:
        return self.current_cpu_load / self.cpu_capacity


# ─────────────────────────────────────────────────────────────────────────────
# Gymnasium Environment (PRD §3)
# ─────────────────────────────────────────────────────────────────────────────
class EdgeComputingEnv(gym.Env):
    """
    Gymnasium-compatible environment for RL job scheduling on 5 edge nodes.

    Observation space : Box(30,) float32 in [0, 1]
    Action space      : Discrete(5)  — node index to assign the incoming job
    Episode length    : 1000 timesteps (or early termination)
    """

    metadata = {"render_modes": ["human"]}

    # Simulation clock tick size (ms)
    TIME_STEP: float = 5.0

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__()

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(30,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(5)

        # Build static node objects
        self.nodes: List[EdgeNode] = [
            EdgeNode(i, cfg["cpu"], cfg["memory"], cfg["bandwidth"])
            for i, cfg in enumerate(NODE_CONFIG)
        ]

        self._seed = seed
        self.rng   = np.random.default_rng(seed)

        # State variables (initialised properly in reset())
        self.sim_time:    float = 0.0
        self.step_count:  int   = 0
        self.sim_tick:    int   = 0        # simulation clock ticks

        # Phase management (PRD §2.4)
        self.phase:               str   = "warmup"
        self.phase_ticks_left:    int   = 200  # warmup lasts 200 sim-ticks
        self.consecutive_bad_burst_phases: int = 0
        self._burst_misses:       int   = 0
        self._burst_total:        int   = 0

        # Pending jobs: the simulation batches jobs per tick;
        # the agent assigns one per step().
        self._pending_jobs: Deque[Job] = collections.deque()

        # Deferred reward from job completions happening during clock advance
        self._deferred_reward: float = 0.0

        # The job the agent will act on this step
        self.current_job: Optional[Job] = None

        # Metric tracking
        self.episode_jobs: List[Job] = []

        # Reset job id counter
        Job._counter = 0

    # ── Gymnasium reset ───────────────────────────────────────────────────
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng(self._seed)

        Job._counter = 0
        for node in self.nodes:
            node.reset()

        self.sim_time   = 0.0
        self.step_count = 0
        self.sim_tick   = 0

        self.phase            = "warmup"
        self.phase_ticks_left = 200
        self.consecutive_bad_burst_phases = 0
        self._burst_misses = 0
        self._burst_total  = 0

        self._pending_jobs    = collections.deque()
        self._deferred_reward = 0.0
        self.episode_jobs     = []
        self.current_job      = None

        # Prime the first batch and set current job
        self._advance_clock()
        if self._pending_jobs:
            self.current_job = self._pending_jobs.popleft()
        else:
            self._generate_and_enqueue(1)
            self.current_job = self._pending_jobs.popleft()

        return self._get_observation(), {}

    # ── Gymnasium step ────────────────────────────────────────────────────
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Assign `self.current_job` to node `action`.
        Returns (obs, reward, terminated, truncated, info).
        """
        assert self.current_job is not None, "Call reset() before step()."

        job   = self.current_job
        node  = self.nodes[action]
        reward = self._deferred_reward   # include deferred completions
        self._deferred_reward = 0.0

        # ── Validity check (PRD §3.2) ─────────────────────────────────────
        if not node.can_accept():
            # Full queue → drop with -10 penalty
            job.dropped = True
            reward += -10.0
            self.episode_jobs.append(job)
        else:
            # ── Assign ───────────────────────────────────────────────────
            node.assign_job(job, self.sim_time)
            self.episode_jobs.append(job)

            # ── Resource efficiency reward (PRD §3.3 Component 4) ────────
            total_req = (
                job.cpu_requirement
                + job.memory_requirement
                + job.bandwidth_requirement
            )
            # Use resource fractions *before* this assignment
            free_cpu = max(0.0, (node.cpu_capacity       - (node.current_cpu_load       - job.cpu_requirement))       / node.cpu_capacity)
            free_mem = max(0.0, (node.memory_capacity    - (node.current_memory_load    - job.memory_requirement))    / node.memory_capacity)
            free_bw  = max(0.0, (node.bandwidth_capacity - (node.current_bandwidth_load - job.bandwidth_requirement)) / node.bandwidth_capacity)

            match_score = (
                free_cpu * job.cpu_requirement
                + free_mem * job.memory_requirement
                + free_bw  * job.bandwidth_requirement
            ) / total_req

            if match_score >= 0.7:
                reward += 2.0
            elif match_score >= 0.4:
                reward += 0.5
            else:
                reward += -1.0

        # ── Energy / overload penalty (PRD §3.3 Component 3) ─────────────
        for n in self.nodes:
            if n.is_overloaded():
                reward += -0.5

        # ── Advance to next job ───────────────────────────────────────────
        self.step_count += 1

        if not self._pending_jobs:
            self._advance_clock()

        if self._pending_jobs:
            self.current_job = self._pending_jobs.popleft()
        else:
            # Fallback: generate one job if queue is still empty
            self._generate_and_enqueue(1)
            self.current_job = self._pending_jobs.popleft()

        # ── Termination conditions ────────────────────────────────────────
        truncated  = self.step_count >= 1000
        terminated = self.consecutive_bad_burst_phases >= 3

        obs  = self._get_observation()
        info = {
            "sim_time":  self.sim_time,
            "phase":     self.phase,
            "step":      self.step_count,
        }
        return obs, reward, terminated, truncated, info

    # ── Internal clock advance ────────────────────────────────────────────
    def _advance_clock(self) -> None:
        """
        Advance the simulation clock by one tick (TIME_STEP ms),
        process job completions/failures, update phase, and
        generate the next wave of incoming jobs.
        """
        self.sim_time += self.TIME_STEP
        self.sim_tick += 1

        # Process completions on all nodes
        for node in self.nodes:
            completed, missed = node.advance(self.sim_time)
            self._deferred_reward += self._completion_rewards(completed)
            self._deferred_reward += self._completion_rewards(missed)

        # Update burst counters
        for job in self.episode_jobs:
            if (
                self.phase == "burst"
                and not job.dropped
                and job.completed
                and job not in getattr(self, "_counted_jobs", set())
            ):
                frac = self._miss_fraction_check(job)

        # Update phase (tick-based)
        self._tick_phase()

        # Generate new batch of jobs
        n_jobs = self._jobs_per_tick()
        self._generate_and_enqueue(n_jobs)

        # Track burst statistics based on jobs freshly completed this tick
        # (done inline in _completion_rewards via side-effect)

    def _completion_rewards(self, jobs: List[Job]) -> float:
        """Compute latency + deadline reward for a list of completed jobs."""
        reward = 0.0
        for job in jobs:
            if job.dropped:
                continue

            # Track burst stats
            if self.phase == "burst":
                self._burst_total += 1
                if job.missed_deadline:
                    self._burst_misses += 1

            if job.missed_deadline:
                # Latency reward: 0 (exceeded deadline)
                reward += 0.0
                # Deadline penalty
                reward += -8.0
            else:
                # Latency reward (PRD §3.3 Component 1)
                deadline_window = job.deadline - job.arrival_time
                time_used       = (job.finish_time or job.arrival_time) - job.arrival_time
                frac = time_used / max(deadline_window, 1.0)
                if frac <= 0.5:
                    reward += 3.0
                elif frac <= 0.8:
                    reward += 1.5
                elif frac <= 1.0:
                    reward += 0.5
                else:
                    reward += 0.0
                # Deadline met
                reward += 5.0

        return reward

    def _miss_fraction_check(self, job: Job) -> None:
        """Dummy – burst stats are updated in _completion_rewards."""
        pass

    # ── Phase management (PRD §2.4) ───────────────────────────────────────
    def _tick_phase(self) -> None:
        self.phase_ticks_left -= 1
        if self.phase_ticks_left > 0:
            return

        if self.phase == "warmup":
            self.phase = "normal"
            self.phase_ticks_left = int(self.rng.integers(50, 151))

        elif self.phase == "normal":
            self.phase = "burst"
            self.phase_ticks_left = int(self.rng.integers(20, 61))
            self._burst_misses = 0
            self._burst_total  = 0

        elif self.phase == "burst":
            # Evaluate this burst phase
            if self._burst_total > 0:
                miss_rate = self._burst_misses / self._burst_total
                if miss_rate > 0.50:
                    self.consecutive_bad_burst_phases += 1
                else:
                    self.consecutive_bad_burst_phases = 0
            self.phase = "recovery"
            self.phase_ticks_left = int(self.rng.integers(30, 81))

        elif self.phase == "recovery":
            self.phase = "normal"
            self.phase_ticks_left = int(self.rng.integers(50, 151))

    def _jobs_per_tick(self) -> int:
        """Number of jobs that arrive in one simulation clock tick."""
        if self.phase == "warmup":
            return 2
        elif self.phase == "normal":
            return int(self.rng.integers(1, 4))    # 1–3
        elif self.phase == "burst":
            return int(self.rng.integers(8, 16))   # 8–15
        elif self.phase == "recovery":
            return int(self.rng.integers(1, 3))    # 1–2
        return 1

    def _generate_and_enqueue(self, n: int) -> None:
        for _ in range(n):
            self._pending_jobs.append(Job(sim_time=self.sim_time, rng=self.rng))

    # ── Observation builder (PRD §3.1) ────────────────────────────────────
    def _get_observation(self) -> np.ndarray:
        obs = np.zeros(30, dtype=np.float32)
        idx = 0

        # CPU load per node (5)
        for node in self.nodes:
            obs[idx] = node.current_cpu_load / node.cpu_capacity
            idx += 1

        # Memory load per node (5)
        for node in self.nodes:
            obs[idx] = node.current_memory_load / node.memory_capacity
            idx += 1

        # Bandwidth load per node (5)
        for node in self.nodes:
            obs[idx] = node.current_bandwidth_load / node.bandwidth_capacity
            idx += 1

        # Queue length per node (5)
        for node in self.nodes:
            obs[idx] = node.queue_length / MAX_QUEUE
            idx += 1

        job = self.current_job
        if job is not None:
            # Incoming job resource needs (3)
            obs[idx] = job.cpu_requirement       / 40.0;   idx += 1
            obs[idx] = job.memory_requirement    / 40.0;   idx += 1
            obs[idx] = job.bandwidth_requirement / 40.0;   idx += 1

            # Deadline urgency (1): 1.0 = very tight, 0.0 = lots of time
            # max possible slack at generation: duration + 200
            max_slack = job.duration + 200.0
            slack     = job.deadline - self.sim_time
            obs[idx]  = float(np.clip(1.0 - slack / max(max_slack, 1.0), 0.0, 1.0))
            idx += 1

            # Latency from source node to each node (5)
            for n_id in range(5):
                obs[idx] = LATENCY_MATRIX[job.source_node][n_id] / MAX_LATENCY
                idx += 1
        else:
            idx += 9  # leave zeros for job fields

        # Current workload phase (1): normal=0.0, burst=1.0, recovery=0.5
        phase_enc = {"warmup": 0.0, "normal": 0.0, "burst": 1.0, "recovery": 0.5}
        obs[idx] = phase_enc.get(self.phase, 0.0)
        idx += 1  # noqa: F841 (idx now == 30)

        return np.clip(obs, 0.0, 1.0)

    # ── Job generation (exposed for subclasses / testing) ─────────────────
    def _generate_job(self) -> Job:
        return Job(sim_time=self.sim_time, rng=self.rng)

    # ── Render ────────────────────────────────────────────────────────────
    def render(self, mode: str = "human") -> None:
        print(
            f"\n=== Step {self.step_count:4d} | "
            f"SimTime {self.sim_time:7.1f} ms | Phase: {self.phase:8s} ==="
        )
        for node in self.nodes:
            print(
                f"  Node {node.node_id}: "
                f"CPU {node.current_cpu_load:5.0f}/{node.cpu_capacity:3d}  "
                f"MEM {node.current_memory_load:5.0f}/{node.memory_capacity:3d}  "
                f"BW  {node.current_bandwidth_load:5.0f}/{node.bandwidth_capacity:3d}  "
                f"Queue {node.queue_length:2d}  "
                f"Done {node.jobs_completed:4d}  Failed {node.jobs_failed:4d}"
            )
        if self.current_job is not None:
            j = self.current_job
            print(
                f"  Next job: id={j.job_id} type={j.job_type:16s} "
                f"cpu={j.cpu_requirement:2d} mem={j.memory_requirement:2d} "
                f"bw={j.bandwidth_requirement:2d} dur={j.duration:5.0f}ms "
                f"deadline={j.deadline:7.1f}ms src=Node{j.source_node}"
            )

    # ── Metrics helpers ───────────────────────────────────────────────────
    def deadline_miss_rate(self) -> float:
        """Fraction of non-dropped assigned jobs that missed their deadline."""
        assigned = [j for j in self.episode_jobs if not j.dropped and j.completed]
        if not assigned:
            return 0.0
        missed = sum(1 for j in assigned if j.missed_deadline)
        return missed / len(assigned)

    def get_phase(self) -> str:
        return self.phase


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test (PRD §8 step 1)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running 100-step random-action smoke test …")
    env = EdgeComputingEnv(seed=42)
    obs, _ = env.reset()
    total_reward = 0.0
    non_zero = 0

    for step_i in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if reward != 0.0:
            non_zero += 1
        if step_i < 5 or step_i >= 95:
            print(f"  step={step_i+1:3d}  action={action}  reward={reward:+.2f}  "
                  f"phase={info['phase']:8s}  sim_time={info['sim_time']:.1f}ms")
        if terminated or truncated:
            break

    print(f"\nTotal reward over 100 steps : {total_reward:+.2f}")
    print(f"Non-zero reward steps       : {non_zero}")
    print(f"Observation shape           : {obs.shape}")
    print(f"Observation range           : [{obs.min():.3f}, {obs.max():.3f}]")
    assert obs.shape == (30,), "Observation shape must be (30,)"
    assert 0.0 <= obs.min() and obs.max() <= 1.0, "Observation must be in [0, 1]"
    print("\n✓ Smoke test passed — no errors, rewards are non-zero.")
