"""
lqg_controller.py
=================
Linear Quadratic Gaussian (LQG) controller for the 5-story benchmark building.

Based on:
  [1] Sadeghi Eshkevari et al. (2021) – RL-Controller (arXiv:2103.07616)
  [2] Lu, Chiang & Tang (1998) – LQG/LTR Control Methodology (J. Eng. Mech.)

LQG = LQR (optimal state-feedback) + Kalman Filter (optimal state estimator).

System model (continuous-time state-space)
------------------------------------------
State  z = [x ; ẋ]   (2n×1)

  ż = A·z + B·u + E·ẍg
  y = C_obs·z + noise         (full-state observation with sensor noise)

Observer (Kalman filter)
------------------------
Uses ZOH (matrix-exponential) exact discretization of the observer ODE:
  ẑ_dot = (A - K_kf·C_obs)·ẑ + B·u + E·ẍg + K_kf·y

Euler integration is NOT used; it is numerically unstable for dt=0.02 s
because |1 + dt·λ| > 1 for the oscillatory observer eigenvalues.

Actuator saturation
-------------------
Control forces are clipped to ±F_max = 100 kN per actuator.

Usage
-----
    lqg = LQGController(M, C, K, actuator_dofs=[0,2,4], dt=0.02)
    lqg.reset()
    for each time step:
        # y_meas : full state estimate (2n,) with sensor noise already added
        # xg_ddot: ground acceleration at the NEW time step (scalar)
        u = lqg.step(y_meas, xg_ddot)
        u_full = lqg.full_state_force(u)
"""

import numpy as np
from scipy.linalg import solve_continuous_are, expm


class LQGController:
    def __init__(self, M, C, K, actuator_dofs, dt,
                 q_disp=1e8, q_vel=5e6, r_ctrl=1e-4,
                 Qn=1e-2, Rn=1e-5,
                 F_max=100_000.0):
        """
        Parameters
        ----------
        M, C, K        : (n×n) mass, damping, stiffness matrices
        actuator_dofs  : list of DOF indices where actuators are placed
        dt             : time step [s]
        q_disp         : displacement penalty weight for LQR cost
        q_vel          : velocity penalty weight for LQR cost
        r_ctrl         : control force penalty weight for LQR cost
        Qn             : process noise covariance scalar (Kalman filter)
        Rn             : sensor noise covariance scalar (Kalman filter)
        F_max          : actuator force saturation limit [N]
        """
        n     = M.shape[0]
        n_act = len(actuator_dofs)
        ns    = 2 * n                    # state dimension
        Minv  = np.linalg.inv(M)

        self.n             = n
        self.ns            = ns
        self.n_act         = n_act
        self.dt            = dt
        self.actuator_dofs = actuator_dofs
        self.Minv          = Minv
        self.F_max         = F_max

        # ── State-space matrices ──────────────────────────────────────
        # Xdot = A_sys·X + B_sys·u + E_vec·ẍg
        A_sys = np.block([
            [np.zeros((n, n)),  np.eye(n)   ],
            [-Minv @ K,        -Minv @ C    ]
        ])

        B_phys = np.zeros((n, n_act))
        for j, dof in enumerate(actuator_dofs):
            B_phys[dof, j] = 1.0

        B_sys = np.vstack([np.zeros((n, n_act)), Minv @ B_phys])

        # Ground acceleration influence vector
        r_vec = np.ones(n)
        E_vec = np.concatenate([np.zeros(n), -r_vec])   # (ns,)

        # Full-state observation (C_obs = I  →  y = full state + noise)
        C_obs = np.eye(ns)

        self.A_sys  = A_sys
        self.B_sys  = B_sys
        self.B_phys = B_phys
        self.E_vec  = E_vec
        self.C_obs  = C_obs

        # ── Open-loop stability check ─────────────────────────────────
        eig_open = np.linalg.eigvals(A_sys)
        assert all(e.real < -1e-9 for e in eig_open), \
            "OPEN-LOOP SYSTEM IS UNSTABLE – check M, C, K matrices"
        print("LQGController: open-loop STABLE ✓")

        # ── LQR design ───────────────────────────────────────────────
        # min J = ∫ (X'QX + u'Ru) dt
        Q_lqr = np.diag([q_disp] * n + [q_vel] * n)
        R_lqr = r_ctrl * np.eye(n_act)

        P_lqr    = solve_continuous_are(A_sys, B_sys, Q_lqr, R_lqr)
        K_lqr    = np.linalg.inv(R_lqr) @ B_sys.T @ P_lqr   # (n_act, ns)
        self.K_lqr = K_lqr

        # Closed-loop LQR stability check
        A_cl   = A_sys - B_sys @ K_lqr
        eig_cl = np.linalg.eigvals(A_cl)
        assert all(e.real < -1e-9 for e in eig_cl), \
            "CLOSED-LOOP (LQR) UNSTABLE – adjust Q/R weights"
        print("LQGController: closed-loop LQR STABLE ✓")

        # ── Kalman filter design ──────────────────────────────────────
        # solve dual Riccati:  A·P + P·A' - P·C'·Rn⁻¹·C·P + Qn = 0
        Qn_mat = Qn * np.eye(ns)
        Rn_mat = Rn * np.eye(ns)

        P_kf   = solve_continuous_are(A_sys.T, C_obs.T, Qn_mat, Rn_mat)
        K_kf   = P_kf @ C_obs.T @ np.linalg.inv(Rn_mat)   # (ns, ns)
        self.K_kf = K_kf

        # Observer A matrix (continuous)
        A_obs   = A_sys - K_kf @ C_obs
        eig_obs = np.linalg.eigvals(A_obs)
        assert all(e.real < -1e-9 for e in eig_obs), \
            "CONTINUOUS OBSERVER (KALMAN) UNSTABLE – adjust Qn/Rn"
        print("LQGController: continuous observer STABLE ✓")

        # ── ZOH (exact) discretization of observer ODE ───────────────
        # Continuous observer:
        #   ẑ_dot = A_obs·ẑ + B_sys·u + E_vec·ag + K_kf·y
        #
        # Augmented input columns: [B_sys | E_vec | K_kf]  (ns × (n_act+1+ns))
        B_aug  = np.hstack([B_sys, E_vec[:, None], K_kf])
        n_cols = B_aug.shape[1]
        n_aug  = ns + n_cols

        Z = np.zeros((n_aug, n_aug))
        Z[:ns, :ns] = A_obs
        Z[:ns, ns:] = B_aug

        Phi_aug = expm(Z * dt)
        Phi     = Phi_aug[:ns, :ns]
        Bd      = Phi_aug[:ns, ns:]

        self.Phi   = Phi                         # (ns, ns)
        self.Bd_u  = Bd[:, :n_act]              # (ns, n_act) – control input
        self.Bd_e  = Bd[:, n_act:n_act+1]       # (ns,  1)    – ground accel
        self.Bd_K  = Bd[:, n_act+1:]            # (ns, ns)    – measurement

        # ZOH discrete stability check (all |λ| < 1)
        eig_disc = np.linalg.eigvals(Phi)
        assert all(abs(e) < 1.0 - 1e-9 for e in eig_disc), \
            "ZOH-DISCRETIZED OBSERVER IS UNSTABLE"
        print("LQGController: ZOH-discretized observer STABLE ✓")
        print(f"  Max |λ_disc| = {max(abs(e) for e in eig_disc):.6f}")

        # ── Internal state ────────────────────────────────────────────
        self.z_est = np.zeros(ns)   # state estimate ẑ

        print(f"\nLQGController initialised")
        print(f"  State dim   : {ns}  |  Actuators : {n_act}")
        print(f"  LQR gains   : q_disp={q_disp:.2e}, q_vel={q_vel:.2e}, r_ctrl={r_ctrl:.2e}")
        print(f"  KF  gains   : Qn={Qn:.2e}, Rn={Rn:.2e}")
        print(f"  Force limit : ±{F_max/1e3:.1f} kN per actuator")
        print(f"  Observer    : ZOH exact discretization (dt={dt}s)")

    # ─────────────────────────────────────────────────────────────────
    def reset(self):
        """Reset controller state (call before each new simulation)."""
        self.z_est = np.zeros(self.ns)

    # ─────────────────────────────────────────────────────────────────
    def step(self, y_meas, xg_ddot):
        """
        One LQG step.

        The call sequence for time step i → i+1 is:

            u[i]       = step(y_meas[i+1], ag[i+1])
            xhat[i+1]  updated internally via ZOH

        Parameters
        ----------
        y_meas   : (2n,) full-state measurement at the NEW time step
                   (i.e. true state + sensor noise, assembled by the caller as:
                    y_meas = np.concatenate([x[i+1], xdot[i+1]]) + noise)
        xg_ddot  : ground acceleration at the NEW time step [m/s²] (scalar)

        Returns
        -------
        u : (n_act,) actuator force commands [N],  saturated to ±F_max
        """
        # ── Control force from current state estimate ─────────────────
        u = np.clip(-self.K_lqr @ self.z_est, -self.F_max, self.F_max)

        # ── ZOH observer update ───────────────────────────────────────
        # ẑ[k+1] = Phi·ẑ[k] + Bd_u·u[k] + Bd_e·ag[k+1] + Bd_K·y[k+1]
        z_next = (self.Phi  @ self.z_est
                + self.Bd_u @ u
                + self.Bd_e @ np.array([xg_ddot])
                + self.Bd_K @ y_meas)

        # Safety reset: if observer diverges, reinitialise from measurement
        if not np.all(np.isfinite(z_next)):
            z_next = y_meas.copy()

        self.z_est = z_next
        return u

    # ─────────────────────────────────────────────────────────────────
    def full_state_force(self, u_act):
        """Map (n_act,) actuator forces → full (n,) DOF force vector."""
        u_full = np.zeros(self.n)
        for i, dof in enumerate(self.actuator_dofs):
            u_full[dof] = u_act[i]
        return u_full