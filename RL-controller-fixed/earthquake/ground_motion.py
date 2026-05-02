"""
ground_motion.py
================
Loaders for real earthquake records (paper §IV-B).

The seven records used in the paper:
    Loma Prieta    (1989)
    Imperial Valley (1979)
    Coalinga       (1983)
    Kobe           (1995)
    Chi-Chi        (1999)
    Northridge     (1994) — Sylmar station
    Northridge     (1994) — W Pico Canyon Rd station

Download AT2 files from https://ngawest2.berkeley.edu and place them
in a 'records/' directory next to this file.
"""

import numpy as np
import os


def load_at2(filepath, scale_to_ms2=True):
    """
    Load a PEER NGA-West2 .AT2 file.

    Returns
    -------
    signal : np.ndarray  acceleration (m/s² if scale_to_ms2=True)
    dt     : float       time step (s)
    """
    g = 9.81
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # Line 4 (index 3) contains NPTS and DT
    header = lines[3].upper()
    dt = None
    for token in header.split(','):
        token = token.strip()
        if 'DT' in token and '=' in token:
            dt = float(token.split('=')[1].split()[0])
    if dt is None:
        raise ValueError(f"Could not parse DT from: {lines[3]!r}")

    values = []
    for line in lines[4:]:
        values.extend(float(v) for v in line.split())

    signal = np.array(values)
    if scale_to_ms2:
        signal = signal * g
    return signal, dt


def load_text(filepath, acc_col=1, dt_col=None, dt=0.01,
              scale=1.0, skiprows=0):
    """Load acceleration from a plain text or CSV file."""
    data   = np.loadtxt(filepath, skiprows=skiprows)
    signal = data[:, acc_col] * scale
    if dt_col is not None:
        dt = float(data[1, dt_col] - data[0, dt_col])
    return signal, dt


def normalize_signal(signal, target_pga=1.0):
    """Scale to a target peak ground acceleration."""
    peak = np.max(np.abs(signal))
    return signal if peak == 0.0 else signal * (target_pga / peak)


def resample_signal(signal, dt_original, dt_target):
    """Linearly resample to a different time step."""
    t_orig = np.arange(len(signal)) * dt_original
    t_new  = np.arange(0, t_orig[-1], dt_target)
    return np.interp(t_new, t_orig, signal), dt_target


# Expected filenames inside a 'records/' directory
RECORD_FILES = {
    'northridge_1':   'RSN942_NORTHR_ALH090.AT2',
    'northridge_2': 'RSN942_NORTHR_ALH360.AT2',
    'kobe':              'RSN1116_KOBE_KJM000.AT2',
    'chi_chi':           'RSN1244_CHICHI_CHY101-E.AT2',
    'loma_prieta':       'RSN752_LOMAP_CAP000.AT2',
    'imperial_valley':   'RSN169_IMPVALL.H_H-DLT262.AT2',
    'coalinga':          'RSN355_COALINGA.H_H-PVP360.AT2',
}


def load_all_records(records_dir='records', dt_solver=0.01):
    """
    Load all seven benchmark records.

    Returns
    -------
    dict : {name: (signal, dt)}
    """
    out = {}
    for name, fname in RECORD_FILES.items():
        fpath = os.path.join(records_dir, fname)
        if not os.path.exists(fpath):
            print(f"[ground_motion] WARNING: {fpath} not found — skipping.")
            continue
        signal, dt = load_at2(fpath)
        signal = signal * 0.7
        if abs(dt - dt_solver) > 1e-6:
            signal, dt = resample_signal(signal, dt, dt_solver)
            signal = signal
        out[name] = (signal, dt)
    return out
