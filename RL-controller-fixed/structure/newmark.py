"""
newmark.py
==========
Newmark-β time integration for an MDOF shear building.

Solves:  M·ẍ + C·ẋ + K·x = −M·r·ẍg + u

Default parameters β=1/4, γ=1/2 give the constant-average-acceleration
method, which is unconditionally stable.
"""

import numpy as np


def newmark_beta(M, C, K, ground_acc, dt,
                 x0=None, xd0=None, u=None,
                 beta=1/4, gamma=1/2):
    """
    Full time-history Newmark-β integration (batch mode).

    Parameters
    ----------
    M, C, K    : (n,n) structural matrices
    ground_acc : (n_steps,) ground acceleration (m/s²)
    dt         : time step (s)
    x0, xd0   : (n,) initial conditions [default: zero]
    u          : (n_steps, n) actuator forces [default: zero]
    beta, gamma: Newmark parameters

    Returns
    -------
    x, xd, xdd : (n_steps, n) response histories
    """
    n_dof   = M.shape[0]
    n_steps = len(ground_acc)
    r       = np.ones(n_dof)            # influence vector

    x   = np.zeros((n_steps, n_dof))
    xd  = np.zeros((n_steps, n_dof))
    xdd = np.zeros((n_steps, n_dof))

    if x0  is not None: x[0]  = x0
    if xd0 is not None: xd[0] = xd0

    u_hist = u if u is not None else np.zeros((n_steps, n_dof))

    # Initial acceleration from EOM
    xdd[0] = np.linalg.inv(M) @ (
        -C @ xd[0] - K @ x[0]
        - M @ r * ground_acc[0]
        + u_hist[0]
    )

    # Effective stiffness (constant for linear system)
    K_eff     = K + (gamma / (beta * dt)) * C + (1 / (beta * dt**2)) * M
    K_eff_inv = np.linalg.inv(K_eff)

    for i in range(n_steps - 1):
        F_ext = -M @ r * ground_acc[i + 1] + u_hist[i + 1]

        P_eff = (
            F_ext
            + M @ (
                (1 / (beta * dt**2)) * x[i]
                + (1 / (beta * dt))  * xd[i]
                + (1 / (2 * beta) - 1) * xdd[i]
            )
            + C @ (
                (gamma / (beta * dt)) * x[i]
                + (gamma / beta - 1)  * xd[i]
                + dt * (gamma / (2 * beta) - 1) * xdd[i]
            )
        )

        x[i + 1] = K_eff_inv @ P_eff

        xdd[i + 1] = (
            (1 / (beta * dt**2)) * (x[i + 1] - x[i])
            - (1 / (beta * dt))  * xd[i]
            - (1 / (2 * beta) - 1) * xdd[i]
        )

        xd[i + 1] = xd[i] + dt * ((1 - gamma) * xdd[i] + gamma * xdd[i + 1])

    return x, xd, xdd
