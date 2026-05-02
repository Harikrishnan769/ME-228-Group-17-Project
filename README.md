# RL-Controller — Active Structural Control via Reinforcement Learning

Implementation of **Sadeghi Eshkevari et al. (2021), "RL-Controller: a reinforcement
learning framework for active structural control"**, arXiv:2103.07616.

---

## Project Structure

```
RL-Controller/
├── structure/
│   ├── building.py            # Mass (M), stiffness (K), Rayleigh damping (C) — Table I
│   ├── newmark.py             # Batch Newmark-β solver (full time history)
│   ├── structural_dynamics.py # Step-wise Newmark-β (used by RL env)
│   └── lqg_controller.py     # LQG baseline controller (LQR + Kalman Filter)
│
├── earthquake/
│   ├── earthquake.py          # Training excitation generator (noise + impulses)
│   └── ground_motion.py       # PEER NGA-West2 AT2 file loader
│
├── environment/
│   └── rl_env.py              # Gym environment (state, action, reward — Eq. 1–2)
│
├── rl/
│   └── sac_agent.py           # SAC agent (Actor, Critic, ReplayBuffer)
│
├── training/
│   └── train_sac.py           # Training loop (1.5M steps, γ=0.999)
│
├── evaluation/
│   └── evaluate.py            # J1–J4 metrics, comparison plots
│
├── tests/
│   ├── test_structure.py      # Week 1–2: structural model verification
│   ├── test_env.py            # Week 4: environment smoke test
│   └── test_lqg.py            # Week 6: LQG baseline test
│
├── records/                   # Place PEER AT2 files here
└── results/
    ├── models/                # Saved model checkpoints
    └── plots/                 # Generated figures
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install numpy scipy gymnasium torch matplotlib
```

### 2. Verify structural model 

```bash
python tests/test_structure.py
```

### 3. Verify RL environment 

```bash
python tests/test_env.py
```

### 4. Verify LQG baseline 

```bash
python tests/test_lqg.py
```

### 5. Train the RL agent

```bash
python training/train_sac.py
```
### 5. Run the evaluations

```bash
python evaluation/evaluate.py
```

Training runs 1.5 million steps (≈ 8-12 hours on GPU, longer on CPU).
Checkpoints are saved to `results/models/`.

### 6. Evaluate (Week 7)

```bash
# Without real earthquake records (synthetic excitation):
python evaluation/evaluate.py --synthetic

# With real PEER records in records/ directory:
python evaluation/evaluate.py --records records/
```

---

## Paper Implementation Details

### Building Model (Table I)

| Story | Mass (×10³ kg) | Stiffness (×10⁶ N/m) |
|-------|----------------|----------------------|
| 1     | 25             | 5                    |
| 2     | 20             | 4                    |
| 3     | 20             | 4                    |
| 4     | 18             | 3                    |
| 5     | 15             | 3                    |

- Rayleigh damping: ζ₁ = 1%, ζ₅ = 5%
- Actuators at stories 1, 3, 5 (DOFs 0, 2, 4)

### RL Framework (§III)

**State** (Eq. 1): `s = [ẍ_hist (5 steps × 5 floors), ẍg, prev_action]`  
**Action**: 3 continuous actuator forces, `F ∈ [−F_max, F_max]`  
**Reward** (Eq. 2): `r = −(w₁‖x̂‖² + w₂‖M̂ẍ‖² + w₃‖û‖²)` (normalised)  
**Algorithm**: SAC (off-policy, entropy-maximisation)  
**Network**: 3 × 128 MLP (actor and critic)  
**γ** = 0.999, **τ** = 0.005  

### Actuator Saturation Fix

The original code set `F_max = 3×10⁴ N`, which is insufficient for a
~98-tonne building under 0.5 m/s² ground motion (peak inertial force ≈ 49 kN,
i.e., 16 kN per actuator). This forced the agent to always hit the force limit
("saturation") regardless of the policy, preventing meaningful learning.

**Fix applied:**
- `F_max = 1×10⁵ N` (100 kN per actuator — adequate headroom)
- SAC's `tanh` squashing gives a smooth, differentiable constraint so forces
  naturally avoid the limits during training
- Reward penalty weight `w₃ = 0.05` (slightly raised) discourages large forces
- State observation normalises accelerations and previous actions to `O(1)`

### Performance Metrics (§IV, Eq. 3–5)

| Metric | Definition | Goal |
|--------|------------|------|
| J1 | max‖δ_C‖ / max‖δ_UC‖ (ISD ratio per story) | < 1 |
| J2 | max‖ẍ_C‖ / max‖ẍ_UC‖ (Acc ratio per story) | < 1 |
| J3 | E_u / E_{Vb,UC} (control energy ratio) | — |
| J4 | max‖V_C‖ / max‖V_UC‖ (story shear ratio) | < 1 |

Paper targets: ~65% ISD reduction, 25% better ISD than LQG on average.

### Earthquake Records

Download from [PEER NGA-West2](https://ngawest2.berkeley.edu) and place in `records/`:
