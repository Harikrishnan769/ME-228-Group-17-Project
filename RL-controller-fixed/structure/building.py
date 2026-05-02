"""
building.py
===========
Defines the 5-story benchmark shear building from Table I of the paper.

    Story | Mass (×10³ kg) | Stiffness (×10⁶ N/m)
    ------|----------------|---------------------
      1   |      25        |        5
      2   |      20        |        4
      3   |      20        |        4
      4   |      18        |        3
      5   |      15        |        3

Rayleigh damping: ζ₁ = 1%, ζ₅ = 5% (paper §IV-A).
Actuators at stories 1, 3, 5 → DOFs 0, 2, 4.
"""

import numpy as np


def get_building_matrices():
    """
    Returns M (mass), K (stiffness) matrices for the 5-story benchmark building.
    Units: kg, N/m.
    """
    masses = np.array([25, 20, 20, 18, 15], dtype=float) * 1e3   # kg
    M = np.diag(masses)

    k_vals = np.array([5, 4, 4, 3, 3], dtype=float) * 1e6        # N/m
    k1, k2, k3, k4, k5 = k_vals

    # Tridiagonal stiffness matrix for shear building
    K = np.array([
        [ k1+k2,    -k2,       0,       0,     0],
        [   -k2,  k2+k3,     -k3,       0,     0],
        [     0,    -k3,   k3+k4,     -k4,     0],
        [     0,      0,     -k4,   k4+k5,   -k5],
        [     0,      0,       0,     -k5,    k5],
    ])

    return M, K


def compute_rayleigh_damping(M, K, zeta1=0.01, zeta5=0.05):
    """
    Rayleigh damping C = α·M + β·K.
    Coefficients are solved so that modes 1 and 5 have damping ratios
    zeta1 and zeta5, respectively (paper §IV-A).

    Returns
    -------
    C      : (n,n) damping matrix
    omega  : (n,) natural frequencies in rad/s (sorted ascending)
    """
    eigvals, _ = np.linalg.eig(np.linalg.inv(M) @ K)
    omega = np.sqrt(np.real(eigvals))
    omega = np.sort(omega)

    omega1 = omega[0]
    omega5 = omega[-1]

    A = np.array([
        [1.0 / (2.0 * omega1), omega1 / 2.0],
        [1.0 / (2.0 * omega5), omega5 / 2.0],
    ])
    b = np.array([zeta1, zeta5])
    alpha, beta = np.linalg.solve(A, b)

    C = alpha * M + beta * K
    return C, omega


def print_building_summary(M, K, C, omega):
    """Utility: print a brief verification summary."""
    n = M.shape[0]
    print("=" * 50)
    print("5-Story Benchmark Building — Verification")
    print("=" * 50)
    print(f"  DOFs : {n}")
    print(f"  Total mass : {np.diag(M).sum()/1e3:.0f} t")
    print("  Natural frequencies (rad/s):", np.round(np.sort(omega), 3))
    freq_hz = np.sort(omega) / (2 * np.pi)
    print("  Natural frequencies (Hz)   :", np.round(freq_hz, 3))
    print("  Periods (s)                :", np.round(1.0 / freq_hz, 3))
    print("=" * 50)
