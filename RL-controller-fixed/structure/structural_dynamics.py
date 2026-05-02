"""
structural_dynamics.py
======================
Step-wise Newmark-β integrator used by the RL environment.
Each call to step() advances the state by one time step dt.
"""

import numpy as np


class StructuralDynamics:
    """
    Maintains the structural state (x, ẋ, ẍ) and advances it
    one time step at a time using the constant-average-acceleration
    Newmark-β scheme (β=1/4, γ=1/2).

    Parameters
    ----------
    M, C, K : (n,n) structural matrices
    dt      : time step (s)
    """

    def __init__(self, M, C, K, dt, beta=1/4, gamma=1/2):
        self.M     = M
        self.C     = C
        self.K     = K
        self.dt    = dt
        self.beta  = beta
        self.gamma = gamma
        self.n     = M.shape[0]
        self.r     = np.ones(self.n)

        # Precompute effective stiffness (constant for linear system)
        K_eff = (
            K
            + (gamma / (beta * dt)) * C
            + (1 / (beta * dt**2))  * M
        )
        self.K_eff_inv = np.linalg.inv(K_eff)

        # State
        self.x   = np.zeros(self.n)
        self.xd  = np.zeros(self.n)
        self.xdd = np.zeros(self.n)

    def reset(self, x0=None, xd0=None):
        """Reset to zero (or supplied) initial conditions."""
        self.x   = np.zeros(self.n) if x0  is None else np.array(x0, dtype=float)
        self.xd  = np.zeros(self.n) if xd0 is None else np.array(xd0, dtype=float)
        # Compute initial acceleration correctly from EOM
        self.xdd = np.linalg.inv(self.M) @ (
            -self.C @ self.xd - self.K @ self.x
        )

    def step(self, u, xg_ddot):
        """
        Advance one time step.

        Parameters
        ----------
        u       : (n,) full-DOF actuator force vector
        xg_ddot : scalar ground acceleration (m/s²)

        Returns
        -------
        x, xd, xdd : (n,) updated response vectors
        """
        beta, gamma, dt = self.beta, self.gamma, self.dt

        F = -self.M @ (self.r * xg_ddot) + u

        P_eff = (
            F
            + self.M @ (
                (1 / (beta * dt**2)) * self.x
                + (1 / (beta * dt))  * self.xd
                + (1 / (2 * beta) - 1) * self.xdd
            )
            + self.C @ (
                (gamma / (beta * dt)) * self.x
                + (gamma / beta - 1)  * self.xd
                + dt * (gamma / (2 * beta) - 1) * self.xdd
            )
        )

        x_new   = self.K_eff_inv @ P_eff
        xdd_new = (
            (1 / (beta * dt**2)) * (x_new - self.x)
            - (1 / (beta * dt))  * self.xd
            - (1 / (2 * beta) - 1) * self.xdd
        )
        xd_new  = self.xd + dt * ((1 - gamma) * self.xdd + gamma * xdd_new)

        self.x   = x_new
        self.xd  = xd_new
        self.xdd = xdd_new

        return self.x.copy(), self.xd.copy(), self.xdd.copy()
