"""
baselines.py
Four classical scheduling baselines for the edge-computing RL environment.

PRD §4: All four schedulers expose a schedule(observation) -> int interface
that returns the node index (0-4) to assign the incoming job.
They do not learn — they use fixed rules.
"""

from __future__ import annotations

from typing import Optional
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Observation index constants (PRD §3.1 — must stay in sync with environment.py)
# ─────────────────────────────────────────────────────────────────────────────
# [0:5]   CPU  load per node  (current_cpu_load  / cpu_capacity)
# [5:10]  MEM  load per node  (current_mem_load  / mem_capacity)
# [10:15] BW   load per node  (current_bw_load   / bw_capacity)
# [15:20] Queue length / 20
# [20]    Job cpu_req  / 40
# [21]    Job mem_req  / 40
# [22]    Job bw_req   / 40
# [23]    Deadline urgency
# [24:29] Latency source→node / 45
# [29]    Phase (0.0=normal, 1.0=burst, 0.5=recovery)

NUM_NODES = 5


def _cpu_load(obs: np.ndarray)   -> np.ndarray: return obs[0:5]
def _mem_load(obs: np.ndarray)   -> np.ndarray: return obs[5:10]
def _bw_load(obs: np.ndarray)    -> np.ndarray: return obs[10:15]
def _queue_len(obs: np.ndarray)  -> np.ndarray: return obs[15:20]
def _cpu_req(obs: np.ndarray)    -> float:      return float(obs[20])
def _mem_req(obs: np.ndarray)    -> float:      return float(obs[21])
def _bw_req(obs: np.ndarray)     -> float:      return float(obs[22])


def _best_fit_score(obs: np.ndarray, node: int) -> float:
    """Resource match score as defined in PRD §3.3 Component 4."""
    free_cpu = max(0.0, 1.0 - float(obs[node]))
    free_mem = max(0.0, 1.0 - float(obs[5 + node]))
    free_bw  = max(0.0, 1.0 - float(obs[10 + node]))

    cpu_req = _cpu_req(obs)
    mem_req = _mem_req(obs)
    bw_req  = _bw_req(obs)
    total_req = cpu_req + mem_req + bw_req

    if total_req == 0.0:
        return 0.0
    return (free_cpu * cpu_req + free_mem * mem_req + free_bw * bw_req) / total_req


# ─────────────────────────────────────────────────────────────────────────────
# 4.1  Round Robin (PRD §4.1)
# ─────────────────────────────────────────────────────────────────────────────
class RoundRobinScheduler:
    """
    Cycles through nodes 0, 1, 2, 3, 4, 0, 1, 2, 3, 4 …
    Completely ignores load, resource requirements, latency, and deadlines.
    Serves as the floor baseline.
    """

    def __init__(self) -> None:
        self._counter: int = -1

    def reset(self) -> None:
        self._counter = -1

    def schedule(self, observation: np.ndarray) -> int:
        self._counter = (self._counter + 1) % NUM_NODES
        return self._counter


# ─────────────────────────────────────────────────────────────────────────────
# 4.2  First Come First Served (PRD §4.2)
# ─────────────────────────────────────────────────────────────────────────────
class FCFSScheduler:
    """
    Simulates FCFS by assigning each incoming job to the node whose queue is
    shortest (i.e., the node that is most likely to become free next and pick
    up the oldest waiting job).  Does not consider which node *fits* the job
    best — purely queue/arrival-order driven.
    """

    def reset(self) -> None:
        pass  # stateless given the observation-based interface

    def schedule(self, observation: np.ndarray) -> int:
        # Proxy for "most likely to serve next": node with shortest queue
        queue_lengths = _queue_len(observation)   # normalised [0, 1]
        return int(np.argmin(queue_lengths))


# ─────────────────────────────────────────────────────────────────────────────
# 4.3  Shortest Job First (PRD §4.3)
# ─────────────────────────────────────────────────────────────────────────────
class SJFScheduler:
    """
    Assigns each incoming job to the node with the lowest current CPU load
    percentage.  Minimises average waiting time in theory but is blind to
    memory, bandwidth, and latency.
    """

    def reset(self) -> None:
        pass

    def schedule(self, observation: np.ndarray) -> int:
        cpu_loads = _cpu_load(observation)   # normalised, lower = more free
        return int(np.argmin(cpu_loads))


# ─────────────────────────────────────────────────────────────────────────────
# 4.4  Best Fit (PRD §4.4)
# ─────────────────────────────────────────────────────────────────────────────
class BestFitScheduler:
    """
    For each incoming job, computes the resource match score for every node
    (identical formula to PRD §3.3 Component 4) and assigns to the highest-
    scoring node.  Resource-aware, but not latency-aware and cannot adapt to
    changing traffic patterns.
    """

    def reset(self) -> None:
        pass

    def schedule(self, observation: np.ndarray) -> int:
        scores = np.array(
            [_best_fit_score(observation, n) for n in range(NUM_NODES)],
            dtype=np.float32,
        )
        return int(np.argmax(scores))


# ─────────────────────────────────────────────────────────────────────────────
# Smoke / integration test (PRD §8 step 2)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from environment import EdgeComputingEnv

    schedulers = {
        "RoundRobin": RoundRobinScheduler(),
        "FCFS":       FCFSScheduler(),
        "SJF":        SJFScheduler(),
        "BestFit":    BestFitScheduler(),
    }

    print("Running one full episode (1000 steps) per baseline …\n")
    print(f"{'Scheduler':<14}  {'Total Reward':>14}  {'Deadline Miss %':>16}  "
          f"{'Completed':>10}  {'Dropped':>8}")
    print("-" * 72)

    for name, scheduler in schedulers.items():
        env = EdgeComputingEnv(seed=42)
        obs, _ = env.reset()
        scheduler.reset()

        total_reward = 0.0
        terminated   = False
        truncated    = False

        while not (terminated or truncated):
            action = scheduler.schedule(obs)
            # Validate action is in 0-4
            assert 0 <= action <= 4, f"{name} returned invalid action {action}"
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        # Metrics
        episode_jobs = env.episode_jobs
        completed    = [j for j in episode_jobs if j.completed and not j.dropped]
        dropped      = [j for j in episode_jobs if j.dropped]
        missed       = [j for j in completed if j.missed_deadline]
        miss_rate    = (len(missed) / len(completed) * 100) if completed else 0.0

        print(
            f"{name:<14}  {total_reward:>14.2f}  {miss_rate:>15.1f}%  "
            f"{len(completed):>10d}  {len(dropped):>8d}"
        )

    print("\n✓ All baselines completed one episode — all actions were valid integers.")
