"""
earthquake.py
=============
Training excitation generator and episode signal wrapper.

Paper §III-A:
  "we define a ground motion generator to apply random noise added to
   random impulses during the training process."

The generator produces signals in physical units (m/s²) that are
realistic for a shear building at dt=0.02 s.
"""

import numpy as np


class Earthquake:
    """Wraps a pre-generated acceleration array for step-wise episode playback."""

    def __init__(self, signal):
        self.signal = np.asarray(signal, dtype=float)
        self.t = 0

    def reset(self):
        self.t = 0

    def step(self):
        """
        Returns
        -------
        val  : float  ground acceleration at this step (m/s²)
        done : bool   True when signal is exhausted
        """
        if self.t >= len(self.signal):
            return 0.0, True
        val   = self.signal[self.t]
        self.t += 1
        done  = (self.t >= len(self.signal))
        return val, done


def generate_random_earthquake(length=2000, dt=0.02):
    """
    Random training excitation: white noise + random impulses.

    Amplitude is kept at a level that produces drifts well within
    the actuator authority so the agent can learn without hitting
    force limits constantly.

    Parameters
    ----------
    length : int   number of time steps
    dt     : float time step (s)  [not used internally, kept for API compat]

    Returns
    -------
    signal : (length,) array in m/s²
    """
    # White noise component: σ = 0.05 m/s²
    noise = np.random.normal(0.0, 0.05, length)

    # Impulse component: up to 10 random impulses of moderate amplitude
    impulses = np.zeros(length)
    n_imp = np.random.randint(5, 11)
    for _ in range(n_imp):
        idx       = np.random.randint(0, length - 15)
        duration  = np.random.randint(5, 15)
        amplitude = np.random.uniform(-0.8, 0.8)  # m/s²
        impulses[idx: idx + duration] += amplitude

    return noise + impulses
