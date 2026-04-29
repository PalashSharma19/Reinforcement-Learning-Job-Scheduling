"""
train.py
Train a PPO agent on the EdgeComputingEnv.

PRD §6: Exact hyperparameters — do not change these values.
Saves the trained model to ppo_scheduler.zip.
Also saves training curve data to training_curve.npz for use by evaluate.py.

Usage:
    python train.py
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

# ── Ensure project root is on the path ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import EdgeComputingEnv

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor


# ─────────────────────────────────────────────────────────────────────────────
# Callback — records per-episode reward for the learning curve chart
# ─────────────────────────────────────────────────────────────────────────────
class LearningCurveCallback(BaseCallback):
    """
    Collects (timestep, mean_episode_reward) pairs every time an episode ends.
    Also prints a progress update every 50 000 timesteps.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.timesteps:       list[int]   = []
        self.episode_rewards: list[float] = []
        self._episode_reward: float       = 0.0
        self._last_print_at:  int         = 0
        self._print_interval: int         = 50_000

    def _on_step(self) -> bool:
        # locals() contains 'rewards' and 'dones' from the vec-env step
        reward = float(self.locals["rewards"][0])
        done   = bool(self.locals["dones"][0])

        self._episode_reward += reward

        if done:
            self.timesteps.append(self.num_timesteps)
            self.episode_rewards.append(self._episode_reward)
            self._episode_reward = 0.0

        # Progress print
        if self.num_timesteps - self._last_print_at >= self._print_interval:
            if self.episode_rewards:
                recent = self.episode_rewards[-min(10, len(self.episode_rewards)):]
                mean_r = np.mean(recent)
                print(
                    f"  [step {self.num_timesteps:>7d}]  "
                    f"mean episode reward (last {len(recent)} eps): {mean_r:+.1f}"
                )
            self._last_print_at = self.num_timesteps

        return True   # continue training

    def save_curve(self, path: str) -> None:
        np.savez(
            path,
            timesteps=np.array(self.timesteps),
            episode_rewards=np.array(self.episode_rewards),
        )
        print(f"\nLearning curve data saved → {path}.npz")


# ─────────────────────────────────────────────────────────────────────────────
# Main training routine
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 64)
    print(" RL Edge Scheduler — PPO Training")
    print("=" * 64)

    # ── Environment ───────────────────────────────────────────────────────
    env = Monitor(EdgeComputingEnv(seed=0))

    # ── PPO — exact hyperparameters from PRD §6 ───────────────────────────
    model = PPO(
        policy        = "MlpPolicy",
        env           = env,
        learning_rate = 0.0003,
        n_steps       = 2048,
        batch_size    = 64,
        n_epochs      = 10,
        gamma         = 0.99,
        verbose       = 1,
        seed          = 0,
    )

    print(f"\nPolicy network : {model.policy}")
    print(f"Total timesteps: 500 000\n")

    # ── Callback ──────────────────────────────────────────────────────────
    curve_cb = LearningCurveCallback(verbose=0)

    # ── Train ─────────────────────────────────────────────────────────────
    t0 = time.time()
    model.learn(
        total_timesteps = 500_000,
        callback        = curve_cb,
        progress_bar    = False,
    )
    elapsed = time.time() - t0

    print(f"\nTraining complete in {elapsed:.1f}s")

    # ── Save model ────────────────────────────────────────────────────────
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_scheduler")
    model.save(save_path)
    print(f"Model saved     → {save_path}.zip")

    # ── Save learning curve data ──────────────────────────────────────────
    curve_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_curve")
    curve_cb.save_curve(curve_path)

    # ── Final summary ─────────────────────────────────────────────────────
    if curve_cb.episode_rewards:
        all_r  = np.array(curve_cb.episode_rewards)
        last20 = all_r[-min(20, len(all_r)):]
        print(f"\nEpisode reward summary:")
        print(f"  Total episodes    : {len(all_r)}")
        print(f"  Early reward mean : {np.mean(all_r[:min(20, len(all_r))]):+.1f}")
        print(f"  Final reward mean : {np.mean(last20):+.1f}")
        trend = "↑ upward" if np.mean(last20) > np.mean(all_r[:min(20, len(all_r))]) else "↓ flat/down"
        print(f"  Reward trend      : {trend}")
    print("\n✓ Run `python evaluate.py` to compare all schedulers and generate charts.")


if __name__ == "__main__":
    main()
