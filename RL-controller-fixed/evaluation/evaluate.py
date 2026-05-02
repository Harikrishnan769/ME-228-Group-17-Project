"""
evaluate.py
===========
Evaluates the trained RL-Controller against LQG and the uncontrolled baseline
on synthetic or real earthquake records. Reproduces the J1–J4 metrics and
plots from paper §IV.

Usage
-----
    # With real records in records/ :
    python evaluation/evaluate.py --records records/

    # With synthetic Northridge-like excitation (no records needed):
    python evaluation/evaluate.py --synthetic

Outputs
-------
    results/plots/response_northridge.png
    results/plots/metrics_comparison.png
    results/plots/actuator_forces.png
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from structure.building          import get_building_matrices, compute_rayleigh_damping
from structure.structural_dynamics import StructuralDynamics
from structure.lqg_controller    import LQGController
from earthquake.ground_motion     import load_all_records
from rl.sac_agent                import SAC

os.makedirs('results/plots', exist_ok=True)

# ── Build structural model ────────────────────────────────────────────────────
M, K     = get_building_matrices()
C, omega = compute_rayleigh_damping(M, K, zeta1=0.01, zeta5=0.05)
n        = M.shape[0]
dt       = 0.02
actuator_dofs = [0, 2, 4]
n_act    = len(actuator_dofs)
F_max    = 1.2e4   # N  — must match RLEnvironment.F_max

# ── LQG controller ────────────────────────────────────────────────────────────
lqg = LQGController(
    M, C, K,
    actuator_dofs=actuator_dofs,
    dt=dt
)

# ── RL agent ─────────────────────────────────────────────────────────────────
from environment.rl_env import RLEnvironment

env        = RLEnvironment(M, C, K, dt=dt)
state_dim  = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
rl_agent   = SAC(state_dim, action_dim, F_max, gamma=0.999)

MODEL_PATH = 'results/models/best_actor_7.pth'
# MODEL_PATH = 'saved/best_actor.pth'
if os.path.exists(MODEL_PATH):
    rl_agent.load(MODEL_PATH)
    print(f"Loaded RL model from {MODEL_PATH}")
else:
    print(f"WARNING: {MODEL_PATH} not found — using untrained agent (for testing only).")


# ── Helper: run one simulation ────────────────────────────────────────────────

def inter_story_drift(x):
    """Compute inter-story drifts from absolute floor displacements."""
    d = np.zeros_like(x)
    d[:, 0] = x[:, 0]
    for s in range(1, x.shape[1]):
        d[:, s] = x[:, s] - x[:, s - 1]
    return d


def run_uncontrolled(ground_acc):
    solver   = StructuralDynamics(M, C, K, dt)
    n_steps  = len(ground_acc)
    x_h      = np.zeros((n_steps, n))
    xd_h     = np.zeros((n_steps, n))
    xdd_h    = np.zeros((n_steps, n))
    for i, ag in enumerate(ground_acc):
        x_h[i], xd_h[i], xdd_h[i] = solver.x.copy(), solver.xd.copy(), solver.xdd.copy()
        solver.step(np.zeros(n), ag)
    return x_h, xd_h, xdd_h


def run_lqg(ground_acc):
    solver   = StructuralDynamics(M, C, K, dt)
    lqg.reset()
    n_steps  = len(ground_acc)
    x_h      = np.zeros((n_steps, n))
    xd_h     = np.zeros((n_steps, n))
    xdd_h    = np.zeros((n_steps, n))
    u_h      = np.zeros((n_steps, n_act))
    for i, ag in enumerate(ground_acc):
        x_h[i], xd_h[i], xdd_h[i] = solver.x.copy(), solver.xd.copy(), solver.xdd.copy()
        y_meas = np.concatenate([solver.x, solver.xd]) + 1e-4 * np.random.randn(2 * n)
        u_act = lqg.step(y_meas, ag)  
        u_h[i] = u_act
        solver.step(lqg.full_state_force(u_act), ag)
    return x_h, xd_h, xdd_h, u_h


def run_rl(ground_acc):
    """Run RL agent deterministically (mean action, no sampling)."""
    from earthquake.earthquake import Earthquake
    solver   = StructuralDynamics(M, C, K, dt)
    n_steps  = len(ground_acc)
    x_h      = np.zeros((n_steps, n))
    xd_h     = np.zeros((n_steps, n))
    xdd_h    = np.zeros((n_steps, n))
    u_h      = np.zeros((n_steps, n_act))

    # Replicate environment state-building logic
    history_len = 15
    acc_hist    = [np.zeros(n) for _ in range(history_len)]
    prev_action = np.zeros(n_act)

    from environment.rl_env import _BS_SCALE

    for i, ag in enumerate(ground_acc):
        x_h[i], xd_h[i], xdd_h[i] = solver.x.copy(), solver.xd.copy(), solver.xdd.copy()

        # Build observation (must match RLEnvironment._get_obs)
        acc_flat = np.concatenate(acc_hist) / (2.0 * _BS_SCALE / M.sum())
        obs      = np.concatenate([acc_flat, [ag], prev_action / F_max]).astype(np.float32)

        action = rl_agent.select_action(obs, deterministic=True)
        action = np.clip(action, -F_max, F_max)
        u_h[i] = action

        u_full = np.zeros(n)
        for k, dof in enumerate(actuator_dofs):
            u_full[dof] = action[k]

        solver.step(u_full, ag)

        acc_hist.pop(0)
        acc_hist.append(solver.xdd.copy())
        prev_action = action.copy()

    return x_h, xd_h, xdd_h, u_h


# ── Performance metrics ───────────────────────────────────────────────────────

def compute_metrics(x_c, xdd_c, u_c, x_uc, xdd_uc):
    """
    J1–J4 as defined in paper Eq. 3–5.
    All are ratios; < 1 means the controller improves on uncontrolled.
    """
    eps = 1e-12

    isd_c  = inter_story_drift(x_c)
    isd_uc = inter_story_drift(x_uc)

    J1 = (np.max(np.abs(isd_c),  axis=0)
        / np.maximum(np.max(np.abs(isd_uc), axis=0), eps))

    J2 = (np.max(np.abs(xdd_c),  axis=0)
        / np.maximum(np.max(np.abs(xdd_uc), axis=0), eps))

    def energy(sig):
        return np.trapezoid(sig**2, dx=dt)

    base_shear_uc = xdd_uc @ M.diagonal()
    Eu  = sum(energy(u_c[:, k]) for k in range(n_act))
    Evb = energy(base_shear_uc)
    J3  = Eu / max(Evb, eps)

    story_shear_uc = np.abs(xdd_uc) * M.diagonal()
    story_shear_c  = np.abs(xdd_c)  * M.diagonal()
    J4 = (np.max(story_shear_c,  axis=0)
        / np.maximum(np.max(story_shear_uc, axis=0), eps))

    return J1, J2, J3, J4


# ── Plot helpers ──────────────────────────────────────────────────────────────

def plot_response(t, x_uc, xdd_uc, x_lqg, xdd_lqg, u_lqg,
                      x_rl,  xdd_rl,  u_rl,
                  title='Northridge (1994)', save_path=None):

    isd_uc  = inter_story_drift(x_uc)
    isd_lqg = inter_story_drift(x_lqg)
    isd_rl  = inter_story_drift(x_rl)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f'Structural Response — {title}', fontsize=13)

    # Story 4 ISD
    ax = axes[0, 0]
    ax.plot(t, isd_uc[:, 3]*1e3,  lw=1.0, label='Uncontrolled', alpha=0.8)
    ax.plot(t, isd_lqg[:, 3]*1e3, lw=1.0, label='LQG',          alpha=0.8)
    ax.plot(t, isd_rl[:, 3]*1e3,  lw=1.0, label='RL',           alpha=0.8)
    ax.set_title('Story 4 Inter-Story Drift')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('ISD (mm)')
    ax.legend(); ax.grid(True, alpha=0.4)

    # Base shear
    ax = axes[0, 1]
    bs_uc  = xdd_uc  @ M.diagonal()
    bs_lqg = xdd_lqg @ M.diagonal()
    bs_rl  = xdd_rl  @ M.diagonal()
    ax.plot(t, bs_uc/1e3,  lw=1.0, label='Uncontrolled', alpha=0.8)
    ax.plot(t, bs_lqg/1e3, lw=1.0, label='LQG',          alpha=0.8)
    ax.plot(t, bs_rl/1e3,  lw=1.0, label='RL',           alpha=0.8)
    ax.set_title('Base Shear')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Base Shear (kN)')
    ax.legend(); ax.grid(True, alpha=0.4)

    # Actuator forces — LQG
    ax = axes[1, 0]
    for k in range(n_act):
        ax.plot(t, u_lqg[:, k]/1e3, lw=0.8,
                label=f'DOF {actuator_dofs[k]+1}', alpha=0.85)
    ax.axhline( F_max/5e2, color='r', ls='--', lw=0.8)
    ax.axhline(-F_max/5e2, color='r', ls='--', lw=0.8, label='±F_max')
    ax.set_title('LQG Actuator Forces')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Force (kN)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.4)

    # Actuator forces — RL
    ax = axes[1, 1]
    for k in range(n_act):
        ax.plot(t, u_rl[:, k]/1e3, lw=0.8,
                label=f'DOF {actuator_dofs[k]+1}', alpha=0.85)
    ax.axhline( F_max/5e2, color='r', ls='--', lw=0.8)
    ax.axhline(-F_max/5e2, color='r', ls='--', lw=0.8, label='±F_max')
    ax.set_title('RL Actuator Forces')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Force (kN)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.4)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved → {save_path}")
    plt.close()


def plot_metrics(J1_dict, J2_dict, J3_dict, J4_dict, save_path=None):
    """Horizontal bar chart of metrics averaged across earthquakes."""
    stories   = np.arange(1, n + 1)
    ctrl_names = ['LQG', 'RL']
    colors     = ['steelblue', 'darkorange']

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle('Performance Metrics — Averaged over Earthquake Records', fontsize=12)

    for ax, Jdict, label in zip(axes, [J1_dict, J2_dict, J3_dict, J4_dict],
                                  ['J1 (ISD ratio)', 'J2 (Acc ratio)', 'J3 (Energy ratio)', 'J4 (Shear ratio)']):
        for i, (name, color) in enumerate(zip(ctrl_names, colors)):
            vals = np.mean(np.stack(Jdict[name]), axis=0)
            offset = (i - 0.5) * 0.3
            bars = ax.barh(stories + offset, vals, 0.3, color=color, alpha=0.8, label=name)
        ax.axvline(1.0, color='k', ls='--', lw=1)
        ax.set_xlabel(label)
        ax.set_ylabel('Story')
        ax.set_title(label)
        ax.legend()
        ax.grid(True, axis='x', alpha=0.4)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved → {save_path}")
    plt.close()


# ── Main evaluation ───────────────────────────────────────────────────────────

def synthetic_northridge_like(length=3000, dt=0.02):
    """
    Synthetic excitation mimicking a moderate earthquake.
    Used when real AT2 records are not available.
    """
    t     = np.arange(length) * dt
    env_t = np.exp(-t / 10.0)
    signal = 0.5 * env_t * (
        0.6 * np.sin(2 * np.pi * 1.5 * t)
        + 0.3 * np.sin(2 * np.pi * 3.0 * t)
        + 0.1 * np.random.randn(length)
    )
    return signal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--records',   default='records',
                        help='Directory with AT2 earthquake records')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use a synthetic excitation (no records needed)')
    args = parser.parse_args()

    # ── Load records ──────────────────────────────────────────────────────
    if args.synthetic:
        records = {'synthetic_northridge_like': (synthetic_northridge_like(), dt)}
        print("Using synthetic excitation (no real records).")
    else:
        records = load_all_records(args.records, dt_solver=dt)
        print (f"Loaded {len(records)} records from {args.records}")
        if not records:
            print("No records found — falling back to synthetic excitation.")
            records = {'synthetic': (synthetic_northridge_like(), dt)}

    # ── Accumulate metrics across records ─────────────────────────────────
    J1_all = {'LQG': [], 'RL': []}
    J2_all = {'LQG': [], 'RL': []}
    J3_all = {'LQG': [], 'RL': []}
    J4_all = {'LQG': [], 'RL': []}

    first_record = True

    for name, (signal, _) in records.items():
        print(f"\n── {name} ({len(signal)} steps, {len(signal)*dt:.1f} s) ──")
        t = np.arange(len(signal)) * dt

        print("  Uncontrolled …")
        x_uc, _, xdd_uc = run_uncontrolled(signal)

        print("  LQG …")
        x_lqg, _, xdd_lqg, u_lqg = run_lqg(signal)

        print("  RL …")
        x_rl, _, xdd_rl, u_rl = run_rl(signal)

        J1_lqg, J2_lqg, J3_lqg, J4_lqg = compute_metrics(x_lqg, xdd_lqg, u_lqg, x_uc, xdd_uc)
        J1_rl,  J2_rl,  J3_rl,  J4_rl  = compute_metrics(x_rl,  xdd_rl,  u_rl,  x_uc, xdd_uc)

        J1_all['LQG'].append(J1_lqg); J1_all['RL'].append(J1_rl)
        J2_all['LQG'].append(J2_lqg); J2_all['RL'].append(J2_rl)
        J3_all['LQG'].append(J3_lqg); J3_all['RL'].append(J3_rl)
        J4_all['LQG'].append(J4_lqg); J4_all['RL'].append(J4_rl)

        isd_uc  = inter_story_drift(x_uc)
        isd_lqg = inter_story_drift(x_lqg)
        isd_rl  = inter_story_drift(x_rl)
        max_isd_uc  = np.max(np.abs(isd_uc))
        max_isd_lqg = np.max(np.abs(isd_lqg))
        max_isd_rl  = np.max(np.abs(isd_rl))

        lqg_red = (1 - max_isd_lqg/max_isd_uc) * 100
        rl_red  = (1 - max_isd_rl /max_isd_uc) * 100

        print(f"  Peak ISD — UC: {max_isd_uc*1e3:.2f} mm | "
              f"LQG: {max_isd_lqg*1e3:.2f} mm (-{lqg_red:.1f}%) | "
              f"RL:  {max_isd_rl*1e3:.2f} mm (-{rl_red:.1f}%)")
        print(f"  J1 LQG: {J1_lqg.mean():.3f}   RL: {J1_rl.mean():.3f}")
        print(f"  J2 LQG: {J2_lqg.mean():.3f}   RL: {J2_rl.mean():.3f}")
        print(f"  J3 LQG: {J3_lqg.mean():.4f}   RL: {J3_rl.mean():.4f}")
        print(f"  J4 LQG: {J4_lqg.mean():.3f}   RL: {J4_rl.mean():.3f}")

        # Plot first record in detail
        if first_record:
            plot_response(
                t, x_uc, xdd_uc, x_lqg, xdd_lqg, u_lqg, x_rl, xdd_rl, u_rl,
                title=name,
                save_path=f'results/plots/response_{name}.png',
            )
            first_record = True

    # ── Summary across all records ─────────────────────────────────────────
    print("\n" + "="*55)
    print("  SUMMARY — averaged over all records")
    print("="*55)
    for ctrl in ('LQG', 'RL'):
        mean_J1 = np.mean([v.mean() for v in J1_all[ctrl]])
        mean_J2 = np.mean([v.mean() for v in J2_all[ctrl]])
        mean_J3 = np.mean([v.mean() for v in J3_all[ctrl]])
        mean_J4 = np.mean([v.mean() for v in J4_all[ctrl]])
        print(f"  {ctrl:4s}  J1̄={mean_J1:.3f}  J2̄={mean_J2:.3f}  J3̄={mean_J3:.4f}  J4̄={mean_J4:.3f}")
    print("="*55)

    # ── Metrics bar chart ─────────────────────────────────────────────────
    plot_metrics(J1_all, J2_all, J3_all, J4_all,
                 save_path='results/plots/metrics_comparison.png')

    print("\nEvaluation complete. Plots saved to results/plots/")


if __name__ == '__main__':
    main()
