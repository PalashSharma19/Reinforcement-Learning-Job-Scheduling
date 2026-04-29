"""
evaluate.py
Compare all 5 schedulers over 20 test episodes each and generate 6 PNG charts.

PRD §7: Test protocol, metrics, and chart specifications.

Usage:
    python evaluate.py            (requires ppo_scheduler.zip from train.py)
"""

from __future__ import annotations

import os
import sys
import warnings
import collections
from typing import Dict, List, Optional, Tuple

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError for ≥ ✓ ✗ etc.)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import EdgeComputingEnv, LATENCY_MATRIX
from baselines import (
    RoundRobinScheduler,
    FCFSScheduler,
    SJFScheduler,
    BestFitScheduler,
)
from stable_baselines3 import PPO

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
NUM_EPISODES  = 20
EPISODE_STEPS = 1000
NUM_NODES     = 5
BASE_SEED     = 200   # episode i uses seed BASE_SEED + i (same for all schedulers)
SAVE_DIR      = os.path.dirname(os.path.abspath(__file__))

SCHEDULER_ORDER = ["RoundRobin", "FCFS", "SJF", "BestFit", "PPO"]
COLORS = {
    "RoundRobin": "#e74c3c",
    "FCFS":       "#e67e22",
    "SJF":        "#f1c40f",
    "BestFit":    "#2ecc71",
    "PPO":        "#3498db",
}


# ─────────────────────────────────────────────────────────────────────────────
# Efficiency helper (mirrors PRD §3.3 Component 4)
# ─────────────────────────────────────────────────────────────────────────────
def _efficiency_score(obs: np.ndarray, action: int) -> float:
    free_cpu = max(0.0, 1.0 - float(obs[action]))
    free_mem = max(0.0, 1.0 - float(obs[5 + action]))
    free_bw  = max(0.0, 1.0 - float(obs[10 + action]))
    cpu_req  = float(obs[20])
    mem_req  = float(obs[21])
    bw_req   = float(obs[22])
    total    = cpu_req + mem_req + bw_req
    if total == 0.0:
        return 0.0
    return (free_cpu * cpu_req + free_mem * mem_req + free_bw * bw_req) / total


# ─────────────────────────────────────────────────────────────────────────────
# Single-episode runner — returns all per-episode data
# ─────────────────────────────────────────────────────────────────────────────
def run_episode(
    scheduler_name: str,
    scheduler,
    seed: int,
    track_node_util: bool = False,
    track_wait_curve: bool = False,
) -> dict:
    """
    Run one full episode and return a metrics dict.

    track_node_util  — record obs[0:5] at each step (for chart5)
    track_wait_curve — record running mean waiting time at each step (for chart6)
    """
    env = EdgeComputingEnv(seed=seed)
    obs, _ = env.reset(seed=seed)

    if hasattr(scheduler, "reset"):
        scheduler.reset()

    total_reward     = 0.0
    efficiency_list: List[float] = []
    step_phases:     List[str]   = []   # phase at each step
    node_util_trace: List[np.ndarray] = []   # obs[0:5] per step
    wait_curve:      List[float] = []         # running mean wait per step

    terminated = truncated = False
    step = 0

    while not (terminated or truncated):
        # Phase snapshot before action
        step_phases.append(env.get_phase())

        # Node CPU util snapshot (obs[0:5])
        if track_node_util:
            node_util_trace.append(obs[0:5].copy())

        # Pick action
        if scheduler_name == "PPO":
            action_raw, _ = scheduler.predict(obs, deterministic=True)
            action = int(action_raw)
        else:
            action = int(scheduler.schedule(obs))

        # Efficiency score for this step
        efficiency_list.append(_efficiency_score(obs, action))

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1

        # Running mean waiting time (over all jobs that have started so far)
        if track_wait_curve:
            started = [
                j for j in env.episode_jobs
                if j.start_time is not None and not j.dropped
            ]
            if started:
                wait = np.mean([j.start_time - j.arrival_time for j in started])
            else:
                wait = 0.0
            wait_curve.append(float(wait))

    # ── Compute metrics from episode jobs ─────────────────────────────────
    jobs         = env.episode_jobs
    completed    = [j for j in jobs if j.completed and not j.dropped]
    dropped      = [j for j in jobs if j.dropped]
    missed       = [j for j in completed if j.missed_deadline]

    total_jobs   = len(jobs)
    n_completed  = len(completed)
    n_missed     = len(missed)
    n_dropped    = len(dropped)

    deadline_miss_rate = (n_missed / n_completed * 100) if n_completed else 0.0

    completion_times = [
        j.finish_time - j.arrival_time
        for j in completed
        if j.finish_time is not None
    ]
    avg_completion_time = float(np.mean(completion_times)) if completion_times else 0.0

    waiting_times = [
        j.start_time - j.arrival_time
        for j in jobs
        if j.start_time is not None and not j.dropped
    ]
    avg_waiting_time = float(np.mean(waiting_times)) if waiting_times else 0.0

    # Node CPU utilisation — mean across all steps from node_util_trace
    # For non-tracked runs, approximate from obs (which contains final snapshot).
    # chart5 only needs RL, so we always track for PPO.
    node_util_mean = (
        float(np.mean([u for u in node_util_trace])) * 100
        if node_util_trace
        else float(np.mean(obs[0:5])) * 100
    )

    throughput = n_completed / max(step, 1)

    # Burst deadline miss rate
    burst_jobs_completed = 0
    burst_jobs_missed    = 0
    for i, j in enumerate(jobs[:len(step_phases)]):
        if step_phases[i] == "burst" and j.completed and not j.dropped:
            burst_jobs_completed += 1
            if j.missed_deadline:
                burst_jobs_missed += 1
    burst_miss_rate = (
        burst_jobs_missed / burst_jobs_completed * 100
        if burst_jobs_completed > 0
        else 0.0
    )

    # Normal-phase deadline miss rate (for chart4)
    normal_jobs_completed = 0
    normal_jobs_missed    = 0
    for i, j in enumerate(jobs[:len(step_phases)]):
        if step_phases[i] == "normal" and j.completed and not j.dropped:
            normal_jobs_completed += 1
            if j.missed_deadline:
                normal_jobs_missed += 1
    normal_miss_rate = (
        normal_jobs_missed / normal_jobs_completed * 100
        if normal_jobs_completed > 0
        else 0.0
    )

    return {
        "total_reward":        total_reward,
        "deadline_miss_rate":  deadline_miss_rate,
        "avg_completion_time": avg_completion_time,
        "avg_waiting_time":    avg_waiting_time,
        "node_util_mean":      node_util_mean,
        "efficiency_score":    float(np.mean(efficiency_list)) if efficiency_list else 0.0,
        "throughput":          throughput,
        "burst_miss_rate":     burst_miss_rate,
        "normal_miss_rate":    normal_miss_rate,
        "node_util_trace":     np.array(node_util_trace) if node_util_trace else None,
        "wait_curve":          wait_curve,
        "steps":               step,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate 20 episodes → mean ± std for every metric
# ─────────────────────────────────────────────────────────────────────────────
SCALAR_METRICS = [
    "deadline_miss_rate",
    "avg_completion_time",
    "avg_waiting_time",
    "node_util_mean",
    "efficiency_score",
    "throughput",
    "burst_miss_rate",
    "normal_miss_rate",
]


def evaluate_scheduler(
    name: str,
    scheduler,
    is_ppo: bool = False,
) -> dict:
    print(f"  Evaluating {name} … ", end="", flush=True)

    scalar_results: Dict[str, List[float]] = {m: [] for m in SCALAR_METRICS}
    node_util_traces: List[np.ndarray] = []
    wait_curves:      List[List[float]] = []

    for ep in range(NUM_EPISODES):
        seed = BASE_SEED + ep
        result = run_episode(
            scheduler_name  = name,
            scheduler       = scheduler,
            seed            = seed,
            track_node_util = is_ppo,
            track_wait_curve= True,
        )
        for m in SCALAR_METRICS:
            scalar_results[m].append(result[m])
        if is_ppo and result["node_util_trace"] is not None:
            node_util_traces.append(result["node_util_trace"])
        wait_curves.append(result["wait_curve"])

    stats: dict = {}
    for m in SCALAR_METRICS:
        arr = np.array(scalar_results[m])
        stats[f"{m}_mean"] = float(np.mean(arr))
        stats[f"{m}_std"]  = float(np.std(arr))

    # Average node util trace over 20 episodes (shape: steps × 5)
    if node_util_traces:
        min_len = min(t.shape[0] for t in node_util_traces)
        stacked = np.stack([t[:min_len] for t in node_util_traces], axis=0)
        stats["node_util_trace_mean"] = np.mean(stacked, axis=0)  # (steps, 5)

    # Average wait curve
    min_wlen = min(len(w) for w in wait_curves)
    wait_arr = np.array([w[:min_wlen] for w in wait_curves])
    stats["wait_curve_mean"] = np.mean(wait_arr, axis=0)

    print(f"done  (miss rate {stats['deadline_miss_rate_mean']:.1f}%)")
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers
# ─────────────────────────────────────────────────────────────────────────────
def _bar_chart(
    filename: str,
    values: List[float],
    errors: List[float],
    title: str,
    ylabel: str,
    lower_is_better: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x  = np.arange(len(SCHEDULER_ORDER))
    cs = [COLORS[s] for s in SCHEDULER_ORDER]

    bars = ax.bar(x, values, yerr=errors, capsize=5, color=cs,
                  edgecolor="black", linewidth=0.7, width=0.6, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(SCHEDULER_ORDER, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(errors) * 0.15,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    arrow = "↓ better" if lower_is_better else "↑ better"
    ax.text(0.98, 0.97, arrow, transform=ax.transAxes,
            ha="right", va="top", fontsize=10, color="gray")

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# The 6 charts
# ─────────────────────────────────────────────────────────────────────────────
def chart1_deadline_miss_rate(all_stats: Dict[str, dict]) -> None:
    """Bar chart — deadline miss rate across all 5 schedulers."""
    vals = [all_stats[s]["deadline_miss_rate_mean"] for s in SCHEDULER_ORDER]
    errs = [all_stats[s]["deadline_miss_rate_std"]  for s in SCHEDULER_ORDER]
    _bar_chart(
        "chart1_deadline_miss_rate.png",
        vals, errs,
        title="Deadline Miss Rate by Scheduler",
        ylabel="Deadline Miss Rate (%)",
        lower_is_better=True,
    )


def chart2_completion_time(all_stats: Dict[str, dict]) -> None:
    """Bar chart — average job completion time."""
    vals = [all_stats[s]["avg_completion_time_mean"] for s in SCHEDULER_ORDER]
    errs = [all_stats[s]["avg_completion_time_std"]  for s in SCHEDULER_ORDER]
    _bar_chart(
        "chart2_completion_time.png",
        vals, errs,
        title="Average Job Completion Time by Scheduler",
        ylabel="Avg Completion Time (ms)",
        lower_is_better=True,
    )


def chart3_learning_curve() -> None:
    """Line chart — cumulative episode reward over training timesteps."""
    curve_path = os.path.join(SAVE_DIR, "training_curve.npz")
    if not os.path.exists(curve_path):
        print("  [SKIP] training_curve.npz not found — run train.py first.")
        return

    data     = np.load(curve_path)
    timesteps = data["timesteps"]
    rewards   = data["episode_rewards"]

    # Cumulative sum of rewards
    cumulative = np.cumsum(rewards)

    # Smooth episode rewards with a rolling window for readability
    window = max(10, len(rewards) // 50)
    kernel = np.ones(window) / window
    smoothed = np.convolve(rewards, kernel, mode="valid")
    smooth_ts = timesteps[window - 1:]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=False)

    # Top: smoothed episode reward
    ax1.plot(smooth_ts, smoothed, color=COLORS["PPO"], linewidth=1.5,
             label=f"Episode reward (rolling avg, window={window})")
    ax1.axhline(np.mean(rewards[-min(50, len(rewards)):]), color="red",
                linestyle="--", linewidth=1, alpha=0.7, label="Final mean reward")
    ax1.set_ylabel("Episode Reward", fontsize=11)
    ax1.set_title("PPO Learning Curve — Training Progress", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)

    # Bottom: cumulative reward
    ax2.plot(timesteps, cumulative, color="#8e44ad", linewidth=1.5)
    ax2.set_xlabel("Training Timestep", fontsize=11)
    ax2.set_ylabel("Cumulative Reward", fontsize=11)
    ax2.set_title("Cumulative Reward Over Training", fontsize=11)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "chart3_learning_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("  Saved chart3_learning_curve.png")


def chart4_burst_comparison(all_stats: Dict[str, dict]) -> None:
    """Grouped bar chart — normal vs burst deadline miss rate per scheduler."""
    normal_vals = [all_stats[s]["normal_miss_rate_mean"] for s in SCHEDULER_ORDER]
    burst_vals  = [all_stats[s]["burst_miss_rate_mean"]  for s in SCHEDULER_ORDER]

    x     = np.arange(len(SCHEDULER_ORDER))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    bars_n = ax.bar(x - width / 2, normal_vals, width, label="Normal phase",
                    color=[COLORS[s] for s in SCHEDULER_ORDER],
                    edgecolor="black", linewidth=0.7, alpha=0.6)
    bars_b = ax.bar(x + width / 2, burst_vals, width, label="Burst phase",
                    color=[COLORS[s] for s in SCHEDULER_ORDER],
                    edgecolor="black", linewidth=0.7, alpha=1.0, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(SCHEDULER_ORDER, fontsize=12)
    ax.set_ylabel("Deadline Miss Rate (%)", fontsize=12)
    ax.set_title("Normal vs Burst Phase Deadline Miss Rate", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    for bar, val in zip(list(bars_n) + list(bars_b), normal_vals + burst_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "chart4_burst_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("  Saved chart4_burst_comparison.png")


def chart5_node_utilisation(all_stats: Dict[str, dict]) -> None:
    """Heatmap — per-node CPU utilisation over time for the RL agent."""
    if "node_util_trace_mean" not in all_stats["PPO"]:
        print("  [SKIP] node_util_trace_mean not available for PPO.")
        return

    trace = all_stats["PPO"]["node_util_trace_mean"]   # shape: (steps, 5)
    # Transpose to (5, steps) — nodes on y-axis
    heat = trace.T * 100   # convert fraction → percent

    # Downsample steps for readability (max 200 columns)
    max_cols = 200
    steps = heat.shape[1]
    if steps > max_cols:
        factor   = steps // max_cols
        heat_ds  = heat[:, :factor * max_cols].reshape(5, -1, factor).mean(axis=2)
        x_labels = np.linspace(0, steps, heat_ds.shape[1], dtype=int)
    else:
        heat_ds  = heat
        x_labels = np.arange(steps)

    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(heat_ds, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100,
                   origin="lower", interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("CPU Utilisation (%)", fontsize=10)

    ax.set_yticks(range(5))
    ax.set_yticklabels([f"Node {i}" for i in range(5)], fontsize=11)
    ax.set_xlabel("Simulation Step", fontsize=11)
    ax.set_title("PPO Agent — Per-Node CPU Utilisation Over Time", fontsize=13, fontweight="bold")

    # X-tick positions
    n_xticks = min(10, heat_ds.shape[1])
    tick_pos  = np.linspace(0, heat_ds.shape[1] - 1, n_xticks, dtype=int)
    tick_labs = np.linspace(0, steps, n_xticks, dtype=int)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labs, fontsize=9)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "chart5_node_utilisation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("  Saved chart5_node_utilisation.png")


def chart6_waiting_time(all_stats: Dict[str, dict]) -> None:
    """Line chart — average waiting time over steps for RL, RR, Best Fit."""
    fig, ax = plt.subplots(figsize=(10, 5))

    highlight = ["PPO", "RoundRobin", "BestFit"]
    lw_map    = {"PPO": 2.5, "RoundRobin": 1.8, "BestFit": 1.8}

    for name in highlight:
        curve = all_stats[name].get("wait_curve_mean")
        if curve is None or len(curve) == 0:
            continue
        steps = np.arange(len(curve))
        ax.plot(steps, curve, color=COLORS[name], linewidth=lw_map[name],
                label=name, alpha=0.9)

    ax.set_xlabel("Simulation Step", fontsize=12)
    ax.set_ylabel("Average Waiting Time (ms)", fontsize=12)
    ax.set_title("Average Job Waiting Time Over Episode\n(RL vs Round Robin vs Best Fit)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "chart6_waiting_time.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("  Saved chart6_waiting_time.png")


# ─────────────────────────────────────────────────────────────────────────────
# Summary table printer
# ─────────────────────────────────────────────────────────────────────────────
def print_summary_table(all_stats: Dict[str, dict]) -> None:
    metrics_display = [
        ("deadline_miss_rate",  "Deadline Miss Rate (%)",      True ),
        ("avg_completion_time", "Avg Completion Time (ms)",    True ),
        ("avg_waiting_time",    "Avg Waiting Time (ms)",       True ),
        ("node_util_mean",      "Node CPU Utilisation (%)",    False),
        ("efficiency_score",    "Resource Efficiency Score",   False),
        ("throughput",          "Throughput (jobs/step)",      False),
        ("burst_miss_rate",     "Burst Deadline Miss Rate (%)",True ),
    ]

    col_w = 28
    hdr   = f"{'Metric':<{col_w}}" + "".join(f"{s:>16}" for s in SCHEDULER_ORDER)
    print("\n" + "=" * (col_w + 16 * len(SCHEDULER_ORDER)))
    print("EVALUATION RESULTS — Mean ± Std across 20 episodes")
    print("=" * (col_w + 16 * len(SCHEDULER_ORDER)))
    print(hdr)
    print("-" * (col_w + 16 * len(SCHEDULER_ORDER)))

    for key, label, lower_better in metrics_display:
        row = f"{label:<{col_w}}"
        vals = [all_stats[s][f"{key}_mean"] for s in SCHEDULER_ORDER]
        best = min(vals) if lower_better else max(vals)
        for s in SCHEDULER_ORDER:
            v    = all_stats[s][f"{key}_mean"]
            std  = all_stats[s][f"{key}_std"]
            mark = " *" if abs(v - best) < 1e-9 else "  "
            row += f"{v:>10.2f}±{std:>4.1f}{mark}"
        print(row)

    print("=" * (col_w + 16 * len(SCHEDULER_ORDER)))
    print("  * = best value for this metric\n")

    # Quick PRD success-criteria check (§9)
    ppo_miss  = all_stats["PPO"]["deadline_miss_rate_mean"]
    rr_miss   = all_stats["RoundRobin"]["deadline_miss_rate_mean"]
    ppo_burst = all_stats["PPO"]["burst_miss_rate_mean"]
    rr_burst  = all_stats["RoundRobin"]["burst_miss_rate_mean"]
    bf_eff    = all_stats["BestFit"]["efficiency_score_mean"]
    ppo_eff   = all_stats["PPO"]["efficiency_score_mean"]
    ppo_ct    = all_stats["PPO"]["avg_completion_time_mean"]

    print("PRD §9 Success Criteria Check:")
    crit1 = ppo_miss < rr_miss * 0.85
    crit2 = ppo_burst < rr_burst * 0.75
    crit3 = all(all_stats["PPO"]["avg_completion_time_mean"] < all_stats[s]["avg_completion_time_mean"]
                for s in ["RoundRobin", "FCFS", "SJF", "BestFit"])
    crit4 = ppo_eff > bf_eff

    print(f"  PPO miss rate < RR by ≥15%:  {'✓ PASS' if crit1 else '✗ FAIL'}"
          f"  (PPO={ppo_miss:.1f}%  RR={rr_miss:.1f}%)")
    print(f"  PPO burst miss < RR by ≥25%: {'✓ PASS' if crit2 else '✗ FAIL'}"
          f"  (PPO={ppo_burst:.1f}%  RR={rr_burst:.1f}%)")
    print(f"  PPO completion < all baselines: {'✓ PASS' if crit3 else '✗ FAIL'}"
          f"  (PPO={ppo_ct:.1f}ms)")
    print(f"  PPO efficiency > BestFit:     {'✓ PASS' if crit4 else '✗ FAIL'}"
          f"  (PPO={ppo_eff:.3f}  BF={bf_eff:.3f})")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 64)
    print(" RL Edge Scheduler — Evaluation")
    print(f" {NUM_EPISODES} test episodes per scheduler | fixed seeds")
    print("=" * 64)

    # ── Load PPO model ───────────────────────────────────────────────────
    model_path = os.path.join(SAVE_DIR, "ppo_scheduler.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Could not find {model_path}\n"
            "Run  python train.py  first to train and save the model."
        )
    print(f"\nLoading PPO model from {model_path} …")
    ppo_model = PPO.load(model_path)
    print("Model loaded.\n")

    # ── Build scheduler registry ─────────────────────────────────────────
    schedulers = {
        "RoundRobin": RoundRobinScheduler(),
        "FCFS":       FCFSScheduler(),
        "SJF":        SJFScheduler(),
        "BestFit":    BestFitScheduler(),
        "PPO":        ppo_model,
    }

    # ── Run evaluations ───────────────────────────────────────────────────
    print("Running evaluations …")
    all_stats: Dict[str, dict] = {}
    for name in SCHEDULER_ORDER:
        all_stats[name] = evaluate_scheduler(
            name,
            schedulers[name],
            is_ppo=(name == "PPO"),
        )

    # ── Print summary table ───────────────────────────────────────────────
    print_summary_table(all_stats)

    # ── Generate charts ───────────────────────────────────────────────────
    print("\nGenerating charts …")
    chart1_deadline_miss_rate(all_stats)
    chart2_completion_time(all_stats)
    chart3_learning_curve()
    chart4_burst_comparison(all_stats)
    chart5_node_utilisation(all_stats)
    chart6_waiting_time(all_stats)

    print("\n✓ All 6 charts saved to:", SAVE_DIR)
    print("  chart1_deadline_miss_rate.png")
    print("  chart2_completion_time.png")
    print("  chart3_learning_curve.png")
    print("  chart4_burst_comparison.png")
    print("  chart5_node_utilisation.png")
    print("  chart6_waiting_time.png")


if __name__ == "__main__":
    main()
