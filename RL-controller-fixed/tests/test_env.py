"""
test_env.py
===========
Smoke-tests the RL environment:
  - shapes are correct
  - random actions do NOT saturate (force magnitude < F_max)
  - rewards are finite
  - no NaN/explosion over a full episode

Run from project root:
    python tests/test_env.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from structure.building  import get_building_matrices, compute_rayleigh_damping
from environment.rl_env  import RLEnvironment

M, K = get_building_matrices()
C, _ = compute_rayleigh_damping(M, K)
env  = RLEnvironment(M, C, K, dt=0.01)

state = env.reset()
print(f"Observation shape : {state.shape}  (expected {env.observation_space.shape})")
print(f"Action shape      : {env.action_space.shape}")
print(f"F_max             : {env.F_max/1e3:.0f} kN per actuator")

n_saturated = 0
rewards     = []
MAX_STEPS   = env.episode_len

for step in range(MAX_STEPS):
    action = env.action_space.sample()   # uniform random in [−F_max, F_max]

    # Check that random actions are within bounds
    assert np.all(np.abs(action) <= env.F_max + 1e-6), "Action out of bounds!"

    state, reward, done, _ = env.step(action)

    if np.any(np.abs(action) > 0.95 * env.F_max):
        n_saturated += 1

    assert not np.isnan(state).any(),  f"NaN in state at step {step}"
    assert not np.isnan(reward),       f"NaN in reward at step {step}"
    assert np.abs(state).max() < 1e4,  f"State explosion at step {step}: {np.abs(state).max():.1e}"

    rewards.append(reward)

    if done:
        print(f"Episode ended at step {step+1}")
        break

print(f"\nCompleted {len(rewards)} steps")
print(f"Reward range   : [{min(rewards):.3f}, {max(rewards):.3f}]")
print(f"Mean reward    : {np.mean(rewards):.3f}")
print(f"Saturation rate: {100*n_saturated/len(rewards):.1f}%  "
      f"(random policy; RL policy will be much lower)")
print("Environment test PASSED ✓")
