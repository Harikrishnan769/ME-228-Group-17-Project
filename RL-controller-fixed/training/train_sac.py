"""
train_sac.py
============
SAC training for the RL-Controller structural control agent.

Paper §IV-A:
  "We train the RL-Controller class for this benchmark building for
   1.5 million iterations to reach optimal policy with SAC."
  "We observe that using five recent acceleration time history records
   for RL-Controller's action evaluation led to the most efficient performance."
  "we set the discount factor (γ) to 0.999"

Usage
-----
    python training/train_sac.py

Outputs (saved to results/)
    results/models/best_actor.pth   — best checkpoint
    results/models/latest.pth       — latest checkpoint (every 50k steps)
    results/plots/training_curve.png
"""
i = 0
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Allow running from project root or from training/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from structure.building         import get_building_matrices, compute_rayleigh_damping, print_building_summary
from environment.rl_env         import RLEnvironment
from rl.sac_agent               import SAC, ReplayBuffer

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
os.makedirs('results/models', exist_ok=True)
os.makedirs('results/plots',  exist_ok=True)

# ── Build structural model ────────────────────────────────────────────────────
M, K     = get_building_matrices()
C, omega = compute_rayleigh_damping(M, K, zeta1=0.01, zeta5=0.05)
print_building_summary(M, K, C, omega)

# ── Environment ───────────────────────────────────────────────────────────────
dt          = 0.02
episode_len = 2000       # 20 s per episode at dt=0.02

env = RLEnvironment(M, C, K, dt=dt, episode_len=episode_len)

state_dim  = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

print(f"\nEnvironment")
print(f"  state_dim  : {state_dim}")
print(f"  action_dim : {action_dim}")
print(f"  F_max      : {max_action/1e3:.0f} kN per actuator")
print(f"  obs shape  : {env.observation_space.shape}")

# ── Agent & Buffer ────────────────────────────────────────────────────────────
agent  = SAC(state_dim, action_dim, max_action, gamma=0.999)
buffer = ReplayBuffer(state_dim, action_dim, size=int(1e6))

# ── Training hyperparameters ──────────────────────────────────────────────────
TOTAL_STEPS    = 1_600_000   # paper: 1.6 million
START_STEPS    = 10_000      # random exploration before learning starts
BATCH_SIZE     = 256
LOG_INTERVAL   = 2_000       # print every N steps
SAVE_INTERVAL  = 50_000      # checkpoint every N steps
UPDATE_FREQ    = 1           # gradient updates per environment step

# ── Logging buffers ───────────────────────────────────────────────────────────
episode_rewards    = []
episode_reward     = 0.0
best_reward        = -np.inf
reward_window      = []          # rewards in current log window
action_norm_window = []          # action magnitudes in current log window
log_steps          = []
log_rewards        = []

state = env.reset()
print(f"\nStarting SAC training — {TOTAL_STEPS:,} steps …\n")

for step in range(1, TOTAL_STEPS + 1):

    # ── Action selection ──────────────────────────────────────────────────
    if step < START_STEPS:
        action = env.action_space.sample()     # random exploration (physical)
    else:
        action = agent.select_action(state)    # policy (physical units)

    # ── Environment step ──────────────────────────────────────────────────
    next_state, reward, done, _ = env.step(action)

    # Store transition with UNIT-SCALE action (critical for stable SAC).
    # The buffer feeds back into the critic and actor; both expect actions
    # in [-1, +1], not Newtons.
    action_unit = agent.to_unit(action)
    buffer.add(state, action_unit, reward, next_state, float(done))
    state          = next_state
    episode_reward += reward

    # ── Learning ─────────────────────────────────────────────────────────
    if step >= START_STEPS and buffer.size >= BATCH_SIZE:
        for _ in range(UPDATE_FREQ):
            agent.update(buffer, BATCH_SIZE)

    # ── Monitoring ───────────────────────────────────────────────────────
    reward_window.append(reward)
    # Per-component magnitude as fraction of F_max (capped at 1.0; the
    # env clips actions, so anything beyond F_max already had no physical
    # effect and shouldn't inflate the saturation reading).
    a_clipped = np.clip(np.abs(action) / max_action, 0.0, 1.0)
    action_norm_window.append(np.mean(a_clipped))

    # ── Episode end ───────────────────────────────────────────────────────
    if done:
        episode_rewards.append(episode_reward)

        if episode_reward > best_reward:
            best_reward = episode_reward
            i += 1
            text = f"results/models/best_actor_{i}.pth"
            agent.save(text)
            print(f"  ★ New best | step {step:>8,} | episode reward: {best_reward:.3f}")

        state          = env.reset()
        episode_reward = 0.0

    # ── Periodic logging ──────────────────────────────────────────────────
    if step % LOG_INTERVAL == 0:
        avg_r = np.mean(reward_window)
        avg_a = np.mean(action_norm_window) * 100   # mean |a|/F_max as %

        log_steps.append(step)
        log_rewards.append(avg_r)

        # Phase tag — random exploration legitimately saturates ~50%
        # of the time on average (uniform sampling), so don't warn there.
        phase = "RAND" if step < START_STEPS else "SAC "

        print(f"Step {step:>8,} [{phase}] | avg reward: {avg_r:>10.4f} "
              f"| mean |a|/F_max: {avg_a:>5.1f}%", flush=True)

        # Saturation warning ONLY in the SAC-policy phase, and only if
        # the policy is *consistently* near the rail.
        if step >= START_STEPS and avg_a > 90.0:
            print(f"  ⚠ Policy near saturation ({avg_a:.1f}% of F_max). "
                  f"If this persists past step ~50k, F_max may be too small.")

        # ── NaN guard ─────────────────────────────────────────────────
        if np.isnan(avg_r):
            print("  ✗ NaN detected — stopping training.")
            break

        reward_window.clear()
        action_norm_window.clear()

    # ── Periodic checkpoint ───────────────────────────────────────────────
    if step % SAVE_INTERVAL == 0:
        agent.save(f'results/models/latest.pth')

# ── Save final model ──────────────────────────────────────────────────────────
agent.save('results/models/final.pth')

# ── Plot training curve ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(log_steps, log_rewards, lw=1.2, color='steelblue')
ax.set_xlabel('Training step')
ax.set_ylabel('Average reward (per log window)')
ax.set_title('SAC Training Curve — RL-Controller (5-story benchmark)')
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('results/plots/training_curve.png', dpi=150)
plt.close()
print("\nTraining curve → results/plots/training_curve.png")

print(f"\nTraining complete.")
print(f"  Best episode reward : {best_reward:.4f}")
print(f"  Total episodes      : {len(episode_rewards)}")
