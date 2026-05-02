"""
LQG Active Structural Controller for 5-Story Benchmark Building
================================================================
Based on:
  [1] Sadeghi Eshkevari et al. (2021) – RL-Controller (arXiv:2103.07616)
  [2] Lu, Chiang & Tang (1998) – LQG/LTR Control Methodology (J. Eng. Mech.)

Building: 5-story shear benchmark (Table I of [1])
  - Masses (x10^3 kg): [25, 20, 20, 18, 15]
  - Stiffnesses (x10^6 N/m): [5, 4, 4, 3, 3]
  - Rayleigh damping: xi_1=1%, xi_5=5%
  - Actuators at stories 1, 3, 5

Controller: Linear Quadratic Gaussian (LQG)
  Full state-space -> Riccati equations for LQR + Kalman gains

Ground motions:
  (a) Band-limited random noise  (0.05g peak, 0-10 Hz, dt=0.02s, 3000 pts)
  (b) RSN942_NORTHR_ALH090.AT2
  (c) RSN942_NORTHR_ALH360.AT2

Metrics: J1 (ISD), J2 (acceleration), J3 (control energy), J4 (story shear)
"""

import numpy as np
from scipy import linalg, signal as sig
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings
warnings.filterwarnings('ignore')

# ======================================================================
# 1. BUILDING MODEL
# ======================================================================
G = 9.81   # m/s^2
n = 5      # stories / DOF

m_vec = np.array([25, 20, 20, 18, 15], dtype=float) * 1e3   # kg
k_vec = np.array([5,  4,  4,  3,  3],  dtype=float) * 1e6   # N/m

M = np.diag(m_vec)

# Tridiagonal stiffness matrix (shear building)
K = np.zeros((n, n))
for i in range(n):
    K[i, i] += k_vec[i]
    if i < n - 1:
        K[i, i]     += k_vec[i + 1]
        K[i, i + 1] -= k_vec[i + 1]
        K[i + 1, i] -= k_vec[i + 1]

# ======================================================================
# 2. RAYLEIGH DAMPING  xi_1=1%, xi_5=5%
# ======================================================================
evals, _ = linalg.eigh(K, M)
omega_n  = np.sqrt(np.abs(evals))   # natural frequencies [rad/s]

xi1, xi5 = 0.01, 0.05
w1, w5   = omega_n[0], omega_n[4]
A_ray    = 0.5 * np.array([[1/w1, w1], [1/w5, w5]])
alpha_r, beta_r = np.linalg.solve(A_ray, np.array([xi1, xi5]))
C_damp   = alpha_r * M + beta_r * K

print("=== Building Modal Properties ===")
print(f"Natural frequencies (Hz): {omega_n/(2*np.pi)}")
print(f"Rayleigh alpha={alpha_r:.5f}, beta={beta_r:.6f}")
xi_modes = [alpha_r/(2*w) + beta_r*w/2 for w in omega_n]
print(f"Modal damping ratios: {[f'{x:.3f}' for x in xi_modes]}")

# ======================================================================
# 3. STATE-SPACE MODEL
#    State X = [x_1..x_5, xdot_1..xdot_5]^T
#    Xdot = A*X + B*u + E*xddot_g
#    Y = C*X  (full-state for Kalman design)
# ======================================================================
Minv = np.linalg.inv(M)
ns   = 2 * n   # state dimension = 10

A_sys = np.block([
    [np.zeros((n, n)),  np.eye(n)      ],
    [-Minv @ K,        -Minv @ C_damp  ]
])

# Actuators at stories 1, 3, 5 (0-indexed: 0, 2, 4)
act_idx  = [0, 2, 4]
n_act    = len(act_idx)
B_phys   = np.zeros((n, n_act))
for j, s in enumerate(act_idx):
    B_phys[s, j] = 1.0

B_sys = np.vstack([np.zeros((n, n_act)), Minv @ B_phys])

# Ground acceleration influence vector (flat, length ns)
r_vec = np.ones(n)
E_vec = np.concatenate([np.zeros(n), -r_vec])

# Full-state observation (used for Kalman filter design)
C_obs = np.eye(ns)

# ======================================================================
# 4. STABILITY CHECK - Open-loop
# ======================================================================
eig_open = np.linalg.eigvals(A_sys)
print("\n=== Open-loop eigenvalues ===")
for e in sorted(eig_open, key=lambda x: x.real):
    print(f"  {e.real:+.4f} {e.imag:+.4f}j")
assert all(e.real < -1e-9 for e in eig_open), "OPEN-LOOP UNSTABLE"
print("  -> Open-loop: STABLE")

# ======================================================================
# 5. LQR GAIN  -  solve continuous algebraic Riccati equation
#    min J = integral(X'QX + u'Ru)dt
# ======================================================================
q_disp = 1e8   # displacement penalty
q_vel  = 5e6  # velocity penalty
r_ctrl = 1e-4  # force penalty (smaller -> more control authority)

Q_lqr = np.diag([q_disp]*n + [q_vel]*n)
R_lqr = r_ctrl * np.eye(n_act)

P_lqr = linalg.solve_continuous_are(A_sys, B_sys, Q_lqr, R_lqr)
K_lqr = np.linalg.inv(R_lqr) @ B_sys.T @ P_lqr   # (n_act, ns)

A_cl   = A_sys - B_sys @ K_lqr
eig_cl = np.linalg.eigvals(A_cl)
print("\n=== Closed-loop LQR eigenvalues ===")
for e in sorted(eig_cl, key=lambda x: x.real):
    print(f"  {e.real:+.4f} {e.imag:+.4f}j")
assert all(e.real < -1e-9 for e in eig_cl), "CLOSED-LOOP (LQR) UNSTABLE"
print("  -> Closed-loop LQR: STABLE")

# ======================================================================
# 6. KALMAN FILTER GAIN - solve dual Riccati equation
# ======================================================================
Qn_kf = 1e-2 * np.eye(ns)   # process noise covariance
Rn_kf = 1e-5 * np.eye(ns)   # sensor noise covariance

P_kf  = linalg.solve_continuous_are(A_sys.T, C_obs.T, Qn_kf, Rn_kf)
K_kf  = P_kf @ C_obs.T @ np.linalg.inv(Rn_kf)   # (ns, ns)

A_obs   = A_sys - K_kf @ C_obs
eig_obs = np.linalg.eigvals(A_obs)
print("\n=== Observer (Kalman) eigenvalues ===")
for e in sorted(eig_obs, key=lambda x: x.real):
    print(f"  {e.real:+.4f} {e.imag:+.4f}j")
assert all(e.real < -1e-9 for e in eig_obs), "OBSERVER UNSTABLE"
print("  -> Observer: STABLE")

# ── ZOH (exact) discretization of observer ODE ─────────────────────────
# Continuous observer: xhat_dot = A_obs*xhat + B_sys*u + E_vec*ag + K_kf*y
# Discretize exactly using matrix exponential (Van Loan's method).
# This avoids Euler instability: Euler has |1+dt*lambda|>1 for oscillatory modes.
_B_obs_aug = np.hstack([B_sys, E_vec[:, None], K_kf])  # (ns, n_act+1+ns)
_n_obs_aug  = ns + _B_obs_aug.shape[1]
_Z_obs      = np.zeros((_n_obs_aug, _n_obs_aug))
_Z_obs[:ns, :ns] = A_obs
_Z_obs[:ns, ns:] = _B_obs_aug
_Phi_aug    = linalg.expm(_Z_obs * (1.0/50))   # use dt placeholder; recomputed in setup
# (actual ZOH matrices are computed inside _newmark_setup for the correct dt)

# Verify ZOH discrete eigenvalues are inside unit circle
def _zoh_observer(dt_val):
    """Return (Phi, Bd_u, Bd_e, Bd_K) for ZOH-discretized observer at given dt."""
    B_aug = np.hstack([B_sys, E_vec[:, None], K_kf])
    n_aug = ns + B_aug.shape[1]
    Z = np.zeros((n_aug, n_aug))
    Z[:ns, :ns] = A_obs
    Z[:ns, ns:] = B_aug
    Phi_aug = linalg.expm(Z * dt_val)
    Phi   = Phi_aug[:ns, :ns]
    Bd    = Phi_aug[:ns, ns:]
    return Phi, Bd[:, :n_act], Bd[:, n_act:n_act+1], Bd[:, n_act+1:]

_Phi_check, *_ = _zoh_observer(0.02)
eig_disc = np.linalg.eigvals(_Phi_check)
print(f"  ZOH discrete |eigenvalues| (all must be < 1): "
      f"{[f'{abs(e):.4f}' for e in sorted(eig_disc, key=abs, reverse=True)]}")
assert all(abs(e) < 1.0 - 1e-9 for e in eig_disc), "ZOH OBSERVER DISCRETE UNSTABLE"
print("  -> ZOH Observer discrete: STABLE")

# ======================================================================
# 7. ACTUATOR FORCE LIMIT (anti-windup saturation)
# ======================================================================
F_max = 100000
print(f"\nActuator force limit: +/-{F_max/1e3:.1f} kN per actuator")


# ======================================================================
# 8. NEWMARK-beta INTEGRATOR (beta=0.25, gamma=0.5 -> unconditionally stable)
# ======================================================================
def _newmark_setup(dt):
    """Precompute Newmark effective stiffness and LU factorization, plus ZOH observer."""
    beta_nm = 0.25; gamma_nm = 0.5
    K_eff   = K + gamma_nm/(beta_nm*dt)*C_damp + 1.0/(beta_nm*dt**2)*M
    K_eff_f = linalg.lu_factor(K_eff)
    Phi, Bd_u, Bd_e, Bd_K = _zoh_observer(dt)
    return beta_nm, gamma_nm, K_eff_f, Phi, Bd_u, Bd_e, Bd_K


def newmark_uncontrolled(ag, dt):
    """Simulate uncontrolled 5-DOF shear building."""
    N = len(ag)
    beta_nm, gamma_nm, K_eff_f, *_ = _newmark_setup(dt)

    x   = np.zeros((N, n))
    xd  = np.zeros((N, n))
    xdd = np.zeros((N, n))

    # Initial acceleration from static equilibrium + ground motion
    xdd[0] = Minv @ (-C_damp @ xd[0] - K @ x[0]) - r_vec * ag[0]

    for i in range(N - 1):
        # Predictors
        xp  = x[i]  + dt*xd[i]  + dt**2*(0.5 - beta_nm)*xdd[i]
        xdp = xd[i] + dt*(1 - gamma_nm)*xdd[i]

        # Effective force  (standard Newmark-beta, expressed in terms of x[i])
        # F_eff = F_ext(t+dt)
        #       + M*[1/(b*dt^2)*x[i] + 1/(b*dt)*xd[i] + (1/(2b)-1)*xdd[i]]
        #       + C*[gamma/(b*dt)*x[i] + (gamma/b-1)*xd[i] + dt*(gamma/(2b)-1)*xdd[i]]
        F = (-M @ (r_vec * ag[i+1])
             + M   @ (1.0/(beta_nm*dt**2)*x[i]
                      + 1.0/(beta_nm*dt)*xd[i]
                      + (0.5/beta_nm - 1.0)*xdd[i])
             + C_damp @ (gamma_nm/(beta_nm*dt)*x[i]
                         + (gamma_nm/beta_nm - 1.0)*xd[i]
                         + dt*(gamma_nm/(2*beta_nm) - 1.0)*xdd[i]))

        x[i+1]   = linalg.lu_solve(K_eff_f, F)
        # Corrector: recover acceleration and velocity from displacement
        xdd[i+1] = (1.0/(beta_nm*dt**2)*(x[i+1] - x[i])
                    - 1.0/(beta_nm*dt)*xd[i]
                    - (0.5/beta_nm - 1.0)*xdd[i])
        xd[i+1]  = xdp + dt*gamma_nm*xdd[i+1]

    # Convert relative accelerations to absolute (add ground acceleration)
    xdd_abs = xdd + (r_vec * ag[:, np.newaxis])
    return x, xd, xdd_abs


def newmark_lqg(ag, dt):
    """Simulate 5-DOF shear building with LQG controller."""
    N = len(ag)
    beta_nm, gamma_nm, K_eff_f, Phi, Bd_u, Bd_e, Bd_K = _newmark_setup(dt)

    x    = np.zeros((N, n))
    xd   = np.zeros((N, n))
    xdd  = np.zeros((N, n))
    u_h  = np.zeros((N, n_act))
    xhat = np.zeros(ns)   # initial state estimate

    xdd[0] = Minv @ (-C_damp @ xd[0] - K @ x[0]) - r_vec * ag[0]

    for i in range(N - 1):
        # ── LQG control: u = -K_lqr * x_hat ───────────────────────
        u_k = np.clip(-K_lqr @ xhat, -F_max, F_max)
        u_h[i] = u_k

        # ── Newmark predictors ──────────────────────────────────────
        xp  = x[i]  + dt*xd[i]  + dt**2*(0.5 - beta_nm)*xdd[i]
        xdp = xd[i] + dt*(1 - gamma_nm)*xdd[i]

        # ── Effective force (external + control) ────────────────────
        # F_eff = F_ext(t+dt) + f_ctrl
        #       + M*[1/(b*dt^2)*x[i] + 1/(b*dt)*xd[i] + (1/(2b)-1)*xdd[i]]
        #       + C*[gamma/(b*dt)*x[i] + (gamma/b-1)*xd[i] + dt*(gamma/(2b)-1)*xdd[i]]
        f_ctrl = B_phys @ u_k
        F = (-M @ (r_vec * ag[i+1]) + f_ctrl
             + M   @ (1.0/(beta_nm*dt**2)*x[i]
                      + 1.0/(beta_nm*dt)*xd[i]
                      + (0.5/beta_nm - 1.0)*xdd[i])
             + C_damp @ (gamma_nm/(beta_nm*dt)*x[i]
                         + (gamma_nm/beta_nm - 1.0)*xd[i]
                         + dt*(gamma_nm/(2*beta_nm) - 1.0)*xdd[i]))

        x[i+1]   = linalg.lu_solve(K_eff_f, F)
        xdd[i+1] = (1.0/(beta_nm*dt**2)*(x[i+1] - x[i])
                    - 1.0/(beta_nm*dt)*xd[i]
                    - (0.5/beta_nm - 1.0)*xdd[i])
        xd[i+1]  = xdp + dt*gamma_nm*xdd[i+1]

        # ── Kalman observer update (ZOH exact discretization) ───────
        # Euler integration (xhat += dt*xhat_dot) is unstable for dt=0.02s
        # because |1 + dt*lambda| > 1 for the oscillatory observer eigenvalues.
        # Use matrix-exponential (ZOH) discretization instead: always stable.
        X_true = np.concatenate([x[i+1], xd[i+1]])
        y_meas = X_true + 1e-4 * np.random.randn(ns)

        # xhat[k+1] = Phi*xhat[k] + Bd_u*u[k] + Bd_e*ag[k+1] + Bd_K*y[k+1]
        xhat = (Phi @ xhat
                + Bd_u @ u_k
                + Bd_e @ np.array([ag[i+1]])
                + Bd_K @ y_meas)

        # Safety reset if observer diverges (should not happen)
        if not np.all(np.isfinite(xhat)):
            xhat = X_true.copy()

    u_h[-1] = np.clip(-K_lqr @ xhat, -F_max, F_max)
    # Convert relative accelerations to absolute (add ground acceleration)
    xdd_abs = xdd + (r_vec * ag[:, np.newaxis])
    return x, xd, xdd_abs, u_h


# ======================================================================
# 9. HELPER FUNCTIONS
# ======================================================================
def isd(x):
    """Inter-story drifts."""
    d = np.zeros_like(x)
    d[:, 0] = x[:, 0]
    d[:, 1:] = np.diff(x, axis=1)
    return d


def story_shear(x):
    """Story shear forces V_i = k_i * ISD_i."""
    return isd(x) * k_vec[np.newaxis, :]


def metrics(x_uc, xdd_uc, x_c, xdd_c, u_h):
    d_uc = isd(x_uc);  d_c = isd(x_c)
    V_uc = story_shear(x_uc); V_c = story_shear(x_c)
    J1 = (np.max(np.abs(d_c),   axis=0) /
          (np.max(np.abs(d_uc),  axis=0) + 1e-14))
    J2 = (np.max(np.abs(xdd_c), axis=0) /
          (np.max(np.abs(xdd_uc),axis=0) + 1e-14))
    E_u  = np.trapezoid(np.sum(u_h**2, axis=1))
    E_Vb = np.trapezoid(V_uc[:, 0]**2)
    J3   = E_u / (E_Vb + 1e-14)
    J4   = (np.max(np.abs(V_c),  axis=0) /
            (np.max(np.abs(V_uc), axis=0) + 1e-14))
    return J1, J2, J3, J4


def read_at2(path):
    with open(path) as f:
        lines = f.readlines()
    hdr  = lines[3]
    npts = int(hdr.split('NPTS=')[1].split(',')[0])
    dt_  = float(hdr.split('DT=')[1].split('SEC')[0])
    vals = []
    for ln in lines[4:]:
        vals.extend(float(x) for x in ln.split())
    ag = np.array(vals[:npts]) * G   # g -> m/s^2
    return np.arange(npts)*dt_, ag, dt_, npts


# ======================================================================
# 10. PLOTTING
# ======================================================================
COLORS  = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
STORIES = [f'Story {i+1}' for i in range(n)]


def plot_case(t, x_uc, xdd_uc, x_c, xdd_c, u_h, ag, title, outpath):
    d_uc = isd(x_uc); d_c = isd(x_c)
    V_uc = story_shear(x_uc); V_c = story_shear(x_c)
    J1, J2, J3, J4 = metrics(x_uc, xdd_uc, x_c, xdd_c, u_h)
    sn = np.arange(1, n+1)

    fig = plt.figure(figsize=(22, 28))
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(6, 3, figure=fig, hspace=0.5, wspace=0.35)

    # Row 0: Ground acceleration (full width)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, ag/G, color='#444444', lw=0.7)
    ax.set_title('Ground Acceleration Input', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Accel (g)', fontsize=8)
    ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    # Row 1: ISD - stories 1, 3, 5
    for col, s in enumerate([0, 2, 4]):
        ax = fig.add_subplot(gs[1, col])
        ax.plot(t, d_uc[:, s]*1000, 'k--', lw=0.8, alpha=0.7, label='Uncontrolled')
        ax.plot(t, d_c[:, s]*1000,  color=COLORS[s], lw=0.9, label='LQG')
        ax.set_title(f'ISD - {STORIES[s]}', fontsize=10)
        ax.set_xlabel('Time (s)', fontsize=8)
        ax.set_ylabel('ISD (mm)', fontsize=8)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    # Row 2: Absolute accelerations - stories 1, 3, 5
    for col, s in enumerate([0, 2, 4]):
        ax = fig.add_subplot(gs[2, col])
        ax.plot(t, xdd_uc[:, s], 'k--', lw=0.8, alpha=0.7, label='Uncontrolled')
        ax.plot(t, xdd_c[:, s],  color=COLORS[s], lw=0.9, label='LQG')
        ax.set_title(f'Abs. Accel - {STORIES[s]}', fontsize=10)
        ax.set_xlabel('Time (s)', fontsize=8)
        ax.set_ylabel('Accel (m/s^2)', fontsize=8)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    # Row 3: Base shear | Actuator forces | Top-floor displacement
    ax = fig.add_subplot(gs[3, 0])
    ax.plot(t, V_uc[:, 0]/1e3, 'k--', lw=0.8, alpha=0.7, label='Uncontrolled')
    ax.plot(t, V_c[:, 0]/1e3,  'b',   lw=0.9, label='LQG')
    ax.set_title('Base Shear (Story 1)', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Shear (kN)', fontsize=8)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    ax = fig.add_subplot(gs[3, 1])
    albl = ['Act@Story1', 'Act@Story3', 'Act@Story5']
    for j in range(n_act):
        ax.plot(t, u_h[:, j]/1e3, lw=0.8, label=albl[j])
    ax.axhline( F_max/1e3, color='r', ls=':', lw=1.0)
    ax.axhline(-F_max/1e3, color='r', ls=':', lw=1.0, label=f'+/-{F_max/1e3:.0f} kN limit')
    ax.set_title('Actuator Control Forces', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Force (kN)', fontsize=8)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    ax = fig.add_subplot(gs[3, 2])
    ax.plot(t, x_uc[:, -1]*1000, 'k--', lw=0.8, alpha=0.7, label='Uncontrolled')
    ax.plot(t, x_c[:, -1]*1000,  'g',   lw=0.9, label='LQG')
    ax.set_title('Top-Floor Displacement', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Disp (mm)', fontsize=8)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_xlim([0, t[-1]])

    # Row 4: Metric bars J1, J2, J4
    for col, (Ji, lbl, clr) in enumerate([
            (J1, 'J1: ISD ratio',   'steelblue'),
            (J2, 'J2: Accel ratio', 'darkorange'),
            (J4, 'J4: Shear ratio', 'purple')]):
        ax = fig.add_subplot(gs[4, col])
        bars = ax.barh(sn, Ji, color=clr, alpha=0.75, edgecolor='k', lw=0.5)
        ax.axvline(1.0, color='r', ls='--', lw=1.0, label='No improvement')
        for bar, v in zip(bars, Ji):
            ax.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2,
                    f'{v:.2f}', va='center', fontsize=7)
        ax.set_title(f'{lbl} (C/UC)', fontsize=9)
        ax.set_xlabel('Ratio  (< 1 = better)', fontsize=8)
        ax.set_ylabel('Story', fontsize=8)
        ax.set_yticks(sn); ax.legend(fontsize=7); ax.grid(True, alpha=0.3, axis='x')

    # Row 5: Max ISD profile | Max accel profile | J3
    ax = fig.add_subplot(gs[5, 0])
    mx_uc = np.max(np.abs(d_uc), axis=0)*1000
    mx_c  = np.max(np.abs(d_c),  axis=0)*1000
    ax.plot(mx_uc, sn, 'ko--', ms=5, lw=1.2, label='Uncontrolled')
    ax.plot(mx_c,  sn, 'bs-',  ms=5, lw=1.2, label='LQG')
    ax.set_title('Max |ISD| Profile', fontsize=10)
    ax.set_xlabel('Max |ISD| (mm)', fontsize=8)
    ax.set_ylabel('Story', fontsize=8)
    ax.set_yticks(sn); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[5, 1])
    ma_uc = np.max(np.abs(xdd_uc), axis=0)
    ma_c  = np.max(np.abs(xdd_c),  axis=0)
    ax.plot(ma_uc, sn, 'ko--', ms=5, lw=1.2, label='Uncontrolled')
    ax.plot(ma_c,  sn, 'rs-',  ms=5, lw=1.2, label='LQG')
    ax.set_title('Max |Accel| Profile', fontsize=10)
    ax.set_xlabel('Max |Accel| (m/s^2)', fontsize=8)
    ax.set_ylabel('Story', fontsize=8)
    ax.set_yticks(sn); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[5, 2])
    ax.bar(['J3\n(ctrl energy\n/ base shear energy)'], [J3],
           color='teal', alpha=0.8, edgecolor='k')
    ax.set_title(f'J3 = {J3:.5f}', fontsize=10)
    ax.set_ylabel('J3', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")

    # Print summary
    print(f"\n  {'Story':<8} {'J1(ISD)':<12} {'J2(Accel)':<12} {'J4(Shear)':<12}")
    print(f"  {'-'*44}")
    for i in range(n):
        print(f"  {i+1:<8} {J1[i]:<12.3f} {J2[i]:<12.3f} {J4[i]:<12.3f}")
    print(f"  J3 = {J3:.5f}")
    print(f"  Avg ISD reduction   : {(1-np.mean(J1))*100:.1f}%")
    print(f"  Avg Accel reduction : {(1-np.mean(J2))*100:.1f}%")
    return J1, J2, J3, J4


# ======================================================================
# 11. RUN SIMULATIONS
# ======================================================================
OUT = './outputs'
os.makedirs(OUT, exist_ok=True)

dt   = 0.02
npts = 3000
t    = np.arange(npts) * dt   # 0 to 59.98 s

np.random.seed(42)

# ── CASE A: Band-limited Random Noise ─────────────────────────────
print("\n" + "="*56)
print("CASE A: Band-limited Random Noise")
print("="*56)
fs    = 1.0 / dt   # 50 Hz
white = np.random.randn(npts)
b_bp, a_bp = sig.butter(4, [0.1/(fs/2), 10.0/(fs/2)], btype='band')
ag_n  = sig.filtfilt(b_bp, a_bp, white)
ag_n  = ag_n / np.max(np.abs(ag_n)) * 0.05 * G   # scale to 0.05g peak
print(f"Peak = {np.max(np.abs(ag_n))/G:.3f}g  |  dt={dt}s  |  N={npts}")

x_uc_n,  _, xdd_uc_n = newmark_uncontrolled(ag_n, dt)
x_c_n,   _, xdd_c_n, u_n = newmark_lqg(ag_n, dt)

assert np.all(np.isfinite(x_c_n))
assert np.all(np.isfinite(x_uc_n))
print("Stability check: PASSED")

J1n, J2n, J3n, J4n = plot_case(
    t, x_uc_n, xdd_uc_n, x_c_n, xdd_c_n, u_n, ag_n,
    "LQG Active Control - Band-limited Random Noise (0-60 s)",
    f"{OUT}/lqg_random_noise.png")

# ── CASE B: Northridge ALH090 ──────────────────────────────────────
print("\n" + "="*56)
print("CASE B: Northridge 1994 - ALH090")
print("="*56)
t90, ag90, dt90, N90 = read_at2('/Users/samridhipatwari/Downloads/RSN942_NORTHR_ALH090.AT2')
print(f"Peak = {np.max(np.abs(ag90))/G:.4f}g  |  dt={dt90}s  |  N={N90}")

x_uc_90,  _, xdd_uc_90 = newmark_uncontrolled(ag90, dt)
x_c_90,   _, xdd_c_90, u_90 = newmark_lqg(ag90, dt)

assert np.all(np.isfinite(x_c_90))
assert np.all(np.isfinite(x_uc_90))
print("Stability check: PASSED")

J1_90, J2_90, J3_90, J4_90 = plot_case(
    t90, x_uc_90, xdd_uc_90, x_c_90, xdd_c_90, u_90, ag90,
    "LQG Active Control - Northridge 1994, ALH090 (0-60 s)",
    f"{OUT}/lqg_northridge_alh090.png")

# ── CASE C: Northridge ALH360 ──────────────────────────────────────
print("\n" + "="*56)
print("CASE C: Northridge 1994 - ALH360")
print("="*56)
t360, ag360, dt360, N360 = read_at2('/Users/samridhipatwari/Downloads/RSN942_NORTHR_ALH360.AT2')
print(f"Peak = {np.max(np.abs(ag360))/G:.4f}g  |  dt={dt360}s  |  N={N360}")

x_uc_360,  _, xdd_uc_360 = newmark_uncontrolled(ag360, dt)
x_c_360,   _, xdd_c_360, u_360 = newmark_lqg(ag360, dt)

assert np.all(np.isfinite(x_c_360))
assert np.all(np.isfinite(x_uc_360))
print("Stability check: PASSED")

J1_360, J2_360, J3_360, J4_360 = plot_case(
    t360, x_uc_360, xdd_uc_360, x_c_360, xdd_c_360, u_360, ag360,
    "LQG Active Control - Northridge 1994, ALH360 (0-60 s)",
    f"{OUT}/lqg_northridge_alh360.png")

# ======================================================================
# 12. COMPARATIVE SUMMARY PLOT
# ======================================================================
print("\nGenerating comparative summary plot...")

case_data = [
    ("Random Noise",     J1n,    J2n,    J3n,    J4n,    x_uc_n,   x_c_n),
    ("Northridge ALH090",J1_90,  J2_90,  J3_90,  J4_90,  x_uc_90,  x_c_90),
    ("Northridge ALH360",J1_360, J2_360, J3_360, J4_360, x_uc_360, x_c_360),
]

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
fig.suptitle('LQG Controller - Comparative Performance Summary\n5-Story Benchmark Building',
             fontsize=14, fontweight='bold')

sn = np.arange(1, n+1)

for row, (lbl, J1r, J2r, J3r, J4r, x_uc_, x_c_) in enumerate(case_data):
    d_uc_ = isd(x_uc_); d_c_ = isd(x_c_)
    mx_uc = np.max(np.abs(d_uc_), axis=0)*1000
    mx_c  = np.max(np.abs(d_c_),  axis=0)*1000
    avg_red = (1 - np.mean(J1r))*100

    # Col 0: J1, J2, J4 per story
    ax = axes[row, 0]
    ax.plot(J1r, sn, 'bs-',  ms=6, lw=1.5, label='J1 (ISD)')
    ax.plot(J2r, sn, 'r^--', ms=6, lw=1.5, label='J2 (Accel)')
    ax.plot(J4r, sn, 'gD:',  ms=6, lw=1.5, label='J4 (Shear)')
    ax.axvline(1.0, color='k', ls=':', lw=1.0)
    ax.set_title(f'{lbl}  -  Performance Metrics', fontsize=9, fontweight='bold')
    ax.set_xlabel('Ratio (< 1 = better)', fontsize=8)
    ax.set_ylabel('Story', fontsize=8)
    ax.set_yticks(sn); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Col 1: Max ISD bar comparison
    ax = axes[row, 1]
    x_pos = np.arange(n)
    ax.bar(x_pos-0.2, mx_uc, 0.4, label='Uncontrolled', color='gray',    alpha=0.7)
    ax.bar(x_pos+0.2, mx_c,  0.4, label='LQG',          color='steelblue', alpha=0.8)
    ax.set_title(f'{lbl}\nMax ISD  (avg {avg_red:.0f}% reduction)', fontsize=9)
    ax.set_xlabel('Story', fontsize=8)
    ax.set_ylabel('Max |ISD| (mm)', fontsize=8)
    ax.set_xticks(x_pos); ax.set_xticklabels([f'S{i+1}' for i in range(n)], fontsize=8)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

    # Col 2: Average metric values summary
    ax = axes[row, 2]
    lbls  = ['J1\n(ISD)', 'J2\n(Accel)', 'J4\n(Shear)']
    avgs  = [np.mean(J1r), np.mean(J2r), np.mean(J4r)]
    clrs  = ['steelblue', 'darkorange', 'purple']
    bars  = ax.bar(lbls, avgs, color=clrs, alpha=0.8, edgecolor='k', lw=0.5)
    ax.axhline(1.0, color='r', ls='--', lw=1.0, label='No improvement')
    for bar, v in zip(bars, avgs):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax.set_title(f'{lbl}\nAvg Metrics  |  J3={J3r:.4f}', fontsize=9)
    ax.set_ylabel('Average ratio', fontsize=8)
    ax.set_ylim([0, max(1.3, max(avgs)+0.15)])
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f"{OUT}/lqg_comparative_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {OUT}/lqg_comparative_summary.png")

# ======================================================================
# 13. FINAL SUMMARY TABLE
# ======================================================================
print("\n" + "="*60)
print("  FINAL PERFORMANCE SUMMARY")
print("="*60)
print(f"  {'Case':<22} {'Avg J1':>8} {'Avg J2':>8} {'J3':>10}")
print(f"  {'-'*48}")
for lbl, J1r, J2r, J3r, J4r, *_ in case_data:
    print(f"  {lbl:<22} {np.mean(J1r):>8.3f} {np.mean(J2r):>8.3f} {J3r:>10.5f}")
print("="*60)
print("\n  J1 < 1 => LQG reduces ISD vs uncontrolled.")
print("  J2 < 1 => LQG reduces accelerations.")
print("  J3     => control energy normalized by uncontrolled base shear energy.")
print("\nOutput files:")
for fn in ['lqg_random_noise.png', 'lqg_northridge_alh090.png',
           'lqg_northridge_alh360.png', 'lqg_comparative_summary.png']:
    print(f"  {OUT}/{fn}")
print("\nALL SIMULATIONS COMPLETE")