"""
rl_env.py
=========
Gym environment for active structural control of the 5-story benchmark
building (Sadeghi Eshkevari et al., RL-Controller, 2021).

Paper equations implemented
---------------------------
State  (Eq. 1):  s = fs(ẍ, ẍg, a)
    → [last 5 steps of floor accelerations (5xn), ẍg, prev_action]

Reward (Eq. 2):  r = fr(x, M·ẍ, a)
    → -(w1·‖drift‖² + w2·‖M̂ẍ‖² + w3·‖û‖²)
      where each term is normalised by a characteristic scale.

Reward scaling (critical for convergence)
-----------------------------------------
Rule: _U_SCALE must equal F_max so the control-effort penalty is O(1)
at saturation, not O(100+).

With _U_SCALE = F_max:
    u_norm at saturation = ‖[F_max, F_max, F_max]‖ / F_max = √3 ≈ 1.73
    u penalty at saturation ≈ w3 × 3 ≈ 0.3                    (comparable
    structural penalty at moderate loading ≈ 0.5–1.5            to struct.)

This is independent of the chosen F_max value.

F_max sizing
------------
Training PGA (generate_random_earthquake): ~0.5 m/s²
Total building mass: 98,000 kg → peak base shear ≈ 49 kN
Per-actuator need at 3 DOFs: ≈ 16 kN
Recommended headroom (2-3×): F_max = 3–5 × 10⁴ N

The old code used 3×10⁴ N (30 kN), which is physically correct.
1×10⁵ N (100 kN) gives 6× headroom — fine if _U_SCALE scales with it.

Inter-story drift
-----------------
Reward and J1 metric use drift d[i] = x[i]−x[i-1], not absolute x[i].
Using x penalises rigid-body translation that causes no structural damage.
"""

import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from structure.structural_dynamics import StructuralDynamics
from earthquake.earthquake import Earthquake, generate_random_earthquake

# ── Characteristic scales for reward normalisation ────────────────────────────
_X_SCALE  = 0.05     # m   — characteristic peak inter-story drift
_BS_SCALE = 3.0e4    # N   — characteristic base shear ≈ M_total × 0.3 m/s²
                     #       (fixed; also used for observation normalisation)

# _U_SCALE is kept in sync with self.F_max at instantiation time.
# The module-level value is the default for external importers (evaluate.py).
_U_SCALE  = 1.0e4    # N  — default = F_max default; overwritten in __init__


class RLEnvironment(gym.Env):
    """
    Gym-compatible environment for RL-based active structural control.

    Parameters
    ----------
    M, C, K    : (n,n) structural matrices
    dt         : float  time step (s)
    episode_len: int    steps per training episode [default: 2000]
    F_max      : float  actuator force limit in N [default: 3e4]
                        3e4 N (30 kN) ≈ 2x peak per-actuator demand at PGA 0.5 m/s².
                        Use 1e5 N only if you also keep _U_SCALE = F_max (this file
                        does that automatically via the global update below).
    """

    metadata = {'render.modes': []}

    def __init__(self, M, C, K, dt=0.02, episode_len=2000, F_max=1.2e4):
        super().__init__()

        self.solver      = StructuralDynamics(M, C, K, dt)
        self.M           = M
        self.dt          = dt
        self.n           = M.shape[0]
        self.episode_len = episode_len

        self.actuator_dofs = [0, 2, 4]
        self.n_act         = len(self.actuator_dofs)

        # ── Actuator force limit ──────────────────────────────────────────
        # Sized to peak per-actuator demand with 2× headroom:
        #   PGA ≈ 0.5 m/s², total mass ≈ 98 t → base shear ≈ 49 kN
        #   3 actuators → ~16 kN each → F_max = 30 kN is physically appropriate.
        self.F_max = float(F_max)

        # Keep module-level _U_SCALE in sync so evaluate.py stays consistent
        global _U_SCALE
        _U_SCALE = self.F_max

        # ── Reward weights ────────────────────────────────────────────────
        # With _U_SCALE = F_max, each reward term is O(1) at moderate loading:
        #   drift_norm   ≈ 0.5–1.0   → w1 term ≈ 0.25–1.0
        #   bs_norm      ≈ 0.5–1.0   → w2 term ≈ 0.125–0.5
        #   u_norm (sat) ≈ 1.73      → w3 term ≈ 0.1 × 3 = 0.3
        # The agent will apply forces whenever they save more than ~0.3 in
        # structural penalties — which is almost always worth doing.
        self.w1 = 1.2
        self.w2 = 0.6
        self.w3 = 0.2   # was 0.5 (too large); 0.1 keeps effort comparable to struct.

        self.history_len = 15

        self.state_history = [np.zeros(self.n) for _ in range(self.history_len)]
        self.prev_action   = np.zeros(self.n_act)
        self.eq            = None
        self._step_count   = 0

        # ── Spaces ────────────────────────────────────────────────────────
        obs_dim = self.n * self.history_len + 1 + self.n_act
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-self.F_max, high=self.F_max,
            shape=(self.n_act,), dtype=np.float32
        )

    # ── Gym API ───────────────────────────────────────────────────────────────

    def reset(self):
        self.solver.reset()
        self.state_history = [np.zeros(self.n) for _ in range(self.history_len)]
        self.prev_action   = np.zeros(self.n_act)
        self._step_count   = 0

        # Clip to prevent pathological spikes from overlapping impulses
        raw    = generate_random_earthquake(length=self.episode_len)
        signal = np.clip(raw, -0.8, 0.8)
        self.eq = Earthquake(signal)

        return self._get_obs(0.0).astype(np.float32)

    def step(self, action):
        action = np.clip(action, -self.F_max, self.F_max)

        u = np.zeros(self.n)
        for i, dof in enumerate(self.actuator_dofs):
            u[dof] = action[i]

        xg_ddot, done = self.eq.step()
        self._step_count += 1

        x, xd, xdd = self.solver.step(u, xg_ddot)
        reward      = self._compute_reward(x, xdd, action)

        self.state_history.pop(0)
        self.state_history.append(xdd.copy())
        self.prev_action = action.copy()

        return self._get_obs(xg_ddot).astype(np.float32), reward, done, {}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_obs(self, xg_ddot):
        acc_hist = np.concatenate(self.state_history) / (2.0 * _BS_SCALE / self.M.sum())
        xg_norm  = np.array([xg_ddot])
        u_norm   = self.prev_action / self.F_max
        return np.concatenate([acc_hist, xg_norm, u_norm])

    def _inter_story_drift(self, x):
        drift    = np.zeros(self.n)
        drift[0] = x[0]
        for i in range(1, self.n):
            drift[i] = x[i] - x[i - 1]
        return drift

    def _compute_reward(self, x, xdd, u):
        """
        r = −(w1·‖drift/X_scale‖² + w2·‖M·ẍ/BS_scale‖² + w3·‖u/F_max‖²)

        Changes from original:
          1. _U_SCALE = F_max   → u-penalty O(1) at saturation (was O(150))
          2. w3 = 0.1           → effort comparable to structural terms (was 0.5)
          3. Inter-story drift  → correct structural objective (was absolute x)
        """
        drift = self._inter_story_drift(x)

        drift_norm = np.linalg.norm(drift)        / _X_SCALE
        bs_norm    = np.linalg.norm(self.M @ xdd) / _BS_SCALE
        u_norm     = np.linalg.norm(u)            / _U_SCALE  # ∈ [0, √n_act]
        
        if self._step_count % 300 == 0:  # print every 300 steps
            print (f"Reward components: "
               f"x: {self.w1 * drift_norm**2:.3f}, "
               f"bs: {self.w2 * bs_norm**2:.3f}, "
               f"u: {self.w3 * u_norm**2:.3f}")
        return -(
            self.w1 * drift_norm**2
            + self.w2 * bs_norm**2
            + self.w3 * u_norm**2
        )

