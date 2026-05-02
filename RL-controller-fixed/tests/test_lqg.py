"""
test_lqg.py
===========
Runs an LQG-controlled simulation against the uncontrolled baseline.
Prints J1–J4 metrics and saves comparison plots.

Run from project root:
    python tests/test_lqg.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from structure.building          import get_building_matrices, compute_rayleigh_damping
from structure.structural_dynamics import StructuralDynamics
from structure.lqg_controller    import LQGController

os.makedirs('results/plots', exist_ok=True)

M, K   = get_building_matrices()
C, omega = compute_rayleigh_damping(M, K, zeta1=0.01, zeta5=0.05)
print("Natural frequencies (rad/s):", np.round(np.sort(omega), 3))

dt      = 0.01
T       = 30.0
t       = np.arange(0, T, dt)
n_steps = len(t)
n       = M.shape[0]

ground_acc    = 0.3 * np.sin(2 * np.pi * 1.5 * t)
actuator_dofs = [0, 2, 4]
F_max         = 1.0e5  # N

lqg = LQGController(M, C, K, actuator_dofs=actuator_dofs, dt=dt,
                    Q_disp=1.0, Q_vel=0.1, R_ctrl=1e-10, Qn=1e-4, Rn=1e-2)


def run(with_lqg=False):
    solver   = StructuralDynamics(M, C, K, dt)
    x_h      = np.zeros((n_steps, n))
    xdd_h    = np.zeros((n_steps, n))
    u_h      = np.zeros((n_steps, len(actuator_dofs)))
    if with_lqg:
        lqg.reset()
    for i, ag in enumerate(ground_acc):
        x_h[i]   = solver.x.copy()
        xdd_h[i] = solver.xdd.copy()
        if with_lqg:
            u_act = np.clip(lqg.step(solver.xdd.copy(), ag), -F_max, F_max)
            u_h[i] = u_act
            u_full = lqg.full_state_force(u_act)
        else:
            u_full = np.zeros(n)
        solver.step(u_full, ag)
    return x_h, xdd_h, u_h

x_uc,  xdd_uc,  _      = run(False)
x_lqg, xdd_lqg, u_lqg  = run(True)

# ISD
isd = lambda x: np.vstack([x[:, 0],
    *[x[:, s] - x[:, s-1] for s in range(1, n)]]).T

isd_uc  = isd(x_uc)
isd_lqg = isd(x_lqg)

eps = 1e-12
J1 = np.max(np.abs(isd_lqg), axis=0) / np.maximum(np.max(np.abs(isd_uc), axis=0), eps)
J2 = np.max(np.abs(xdd_lqg), axis=0) / np.maximum(np.max(np.abs(xdd_uc), axis=0), eps)

print(f"\nJ1 (ISD ratio per story): {np.round(J1, 3)}  mean={J1.mean():.3f}")
print(f"J2 (Acc ratio per story): {np.round(J2, 3)}  mean={J2.mean():.3f}")
print(f"Force peak: {np.abs(u_lqg).max()/1e3:.1f} kN  (F_max={F_max/1e3:.0f} kN)")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle('LQG Controller — Benchmark Building', fontsize=12)

axes[0,0].plot(t, x_uc[:,-1]*100, label='Uncontrolled')
axes[0,0].plot(t, x_lqg[:,-1]*100, label='LQG')
axes[0,0].set(title='Top Floor Displacement', xlabel='Time (s)', ylabel='cm')
axes[0,0].legend(); axes[0,0].grid(True, alpha=0.4)

axes[0,1].plot(t, isd_uc[:,3]*1e3, label='Uncontrolled')
axes[0,1].plot(t, isd_lqg[:,3]*1e3, label='LQG')
axes[0,1].set(title='Story 4 ISD', xlabel='Time (s)', ylabel='mm')
axes[0,1].legend(); axes[0,1].grid(True, alpha=0.4)

stories = np.arange(1, n+1)
axes[1,0].barh(stories, J1, color=['g' if v<1 else 'r' for v in J1])
axes[1,0].axvline(1.0, color='k', ls='--')
axes[1,0].set(title='J1 per Story', xlabel='J1 (<1=improvement)', ylabel='Story')
axes[1,0].grid(True, axis='x', alpha=0.4)

for k in range(len(actuator_dofs)):
    axes[1,1].plot(t, u_lqg[:,k]/1e3, lw=0.8, label=f'DOF {actuator_dofs[k]+1}')
axes[1,1].axhline(F_max/1e3, color='r', ls='--', lw=0.8, label='±F_max')
axes[1,1].axhline(-F_max/1e3, color='r', ls='--', lw=0.8)
axes[1,1].set(title='LQG Actuator Forces', xlabel='Time (s)', ylabel='kN')
axes[1,1].legend(fontsize=8); axes[1,1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('results/plots/lqg_test.png', dpi=130)
print("Plot → results/plots/lqg_test.png")
