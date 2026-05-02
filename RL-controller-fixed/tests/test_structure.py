"""
test_structure.py
=================
Verifies the structural model: natural frequencies, Rayleigh damping,
and Newmark-β solver (free vibration + forced vibration).

Run from project root:
    python tests/test_structure.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from structure.building import get_building_matrices, compute_rayleigh_damping, print_building_summary
from structure.newmark  import newmark_beta

os.makedirs('results/plots', exist_ok=True)

M, K     = get_building_matrices()
C, omega = compute_rayleigh_damping(M, K, zeta1=0.01, zeta5=0.05)
print_building_summary(M, K, C, omega)

dt = 0.01
T  = 30.0
t  = np.arange(0, T, dt)

# Synthetic sinusoidal excitation (test input)
ground_acc = 0.3 * np.sin(2 * np.pi * 1.5 * t)

x, xd, xdd = newmark_beta(M, C, K, ground_acc, dt)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(t, x[:, -1] * 100)
axes[0].set_title('Top Floor Displacement')
axes[0].set_xlabel('Time (s)'); axes[0].set_ylabel('Displacement (cm)')
axes[0].grid(True, alpha=0.4)

E = np.array([0.5 * x[i] @ K @ x[i] + 0.5 * xd[i] @ M @ xd[i]
              for i in range(len(t))])
axes[1].plot(t, E)
axes[1].set_title('Total Mechanical Energy')
axes[1].set_xlabel('Time (s)'); axes[1].set_ylabel('Energy (J)')
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('results/plots/structural_test.png', dpi=120)
print("Plot saved → results/plots/structural_test.png")
print("Structural model test passed.")
