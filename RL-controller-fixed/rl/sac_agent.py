"""
sac_agent.py
============
Soft Actor-Critic (SAC) implementation for structural control.

Paper §III-B and §IV:
  • "The best performing methods for this problem are ... SAC"
  • "SAC is an off-policy optimization method which seeks to maximize
     entropy, for broader exploration, and the expected reward"
  • "The architecture of the neural network is a multilayer perceptron
     network with three layers, each of size 128."
  • "we set the discount factor (γ) to 0.999"
  • "SAC … achieves a better computational efficiency"

The tanh squashing inside Actor.sample() means the raw network output
is mapped to [−1, 1] and then scaled by max_action. This gives a
smooth, differentiable bound on actions WITHOUT hard saturation —
precisely the fix needed for the force-saturation problem observed
during training.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, size=int(1e6)):
        self.ptr      = 0
        self.size     = 0
        self.max_size = size

        self.state      = np.zeros((size, state_dim), dtype=np.float32)
        self.action     = np.zeros((size, action_dim), dtype=np.float32)
        self.reward     = np.zeros((size, 1), dtype=np.float32)
        self.next_state = np.zeros((size, state_dim), dtype=np.float32)
        self.done       = np.zeros((size, 1), dtype=np.float32)

    def add(self, s, a, r, s2, d):
        self.state[self.ptr]      = s
        self.action[self.ptr]     = a
        self.reward[self.ptr]     = r
        self.next_state[self.ptr] = s2
        self.done[self.ptr]       = d
        self.ptr  = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size=256):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[idx]).to(device),
            torch.FloatTensor(self.action[idx]).to(device),
            torch.FloatTensor(self.reward[idx]).to(device),
            torch.FloatTensor(self.next_state[idx]).to(device),
            torch.FloatTensor(self.done[idx]).to(device),
        )


# ── Networks ──────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """3-hidden-layer MLP, 128 neurons each (paper §III-B)."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    """
    Stochastic actor with tanh squashing.

    The network always outputs unit-scale actions in [-1, +1]. Scaling to
    physical units (Newtons) happens OUTSIDE the gradient path, in
    SAC.select_action(). This keeps Q-values, log-probs, and gradients
    numerically well-conditioned regardless of the physical action scale.
    """
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net        = MLP(state_dim, action_dim * 2)
        self.LOG_STD_MIN = -5
        self.LOG_STD_MAX = 2

    def forward(self, state):
        out             = self.net(state)
        mean, log_std   = torch.chunk(out, 2, dim=-1)
        log_std         = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std.exp()

    def sample(self, state):
        """Sample an action in [-1, +1] (unit scale)."""
        mean, std   = self(state)
        dist        = torch.distributions.Normal(mean, std)
        x_t         = dist.rsample()               # reparameterisation trick
        y_t         = torch.tanh(x_t)              # in [-1, 1]

        # Log-prob with tanh correction (Appendix C of SAC paper).
        # No max_action factor here — keeps log-prob numerically stable.
        log_prob    = dist.log_prob(x_t)
        log_prob   -= torch.log(1.0 - y_t.pow(2) + 1e-6)
        log_prob    = log_prob.sum(dim=-1, keepdim=True)

        return y_t, log_prob

    def get_deterministic_action(self, state):
        """Deterministic action in [-1, +1] for evaluation."""
        mean, _ = self(state)
        return torch.tanh(mean)


class Critic(nn.Module):
    """Twin Q-networks (clipped double Q-learning)."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1 = MLP(state_dim + action_dim, 1)
        self.q2 = MLP(state_dim + action_dim, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


# ── SAC Agent ─────────────────────────────────────────────────────────────────

class SAC:
    """
    Soft Actor-Critic agent.

    All internal computation (network outputs, replay buffer, critic Q-values,
    log-probs) is done in UNIT-SCALE actions in [-1, +1]. Scaling to physical
    units (Newtons) happens only at the env boundary in select_action().
    This keeps the optimisation numerically well-conditioned even for very
    large F_max values like 1e5 N.

    Key hyperparameters (paper-matched)
    ------------------------------------
    gamma       = 0.999  (paper §IV-A: "discount factor set to 0.999")
    tau         = 0.005  (standard soft target update)
    lr          = 3e-4   (standard Adam learning rate for SAC)
    target_entropy = -action_dim  (standard auto-tuned entropy target)
    """

    def __init__(self, state_dim, action_dim, max_action,
                 gamma=0.999, tau=0.005, lr=3e-4):

        self.max_action     = float(max_action)   # physical scale (N)
        self.action_dim     = action_dim

        self.actor          = Actor(state_dim, action_dim).to(device)
        self.critic         = Critic(state_dim, action_dim).to(device)
        self.critic_target  = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt  = torch.optim.Adam(self.actor.parameters(),  lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # Automatic entropy tuning
        self.log_alpha       = torch.tensor(0.0, requires_grad=True, device=device)
        self.alpha_opt       = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy  = -float(action_dim)

        self.gamma  = gamma
        self.tau    = tau

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state, deterministic=False):
        """
        Returns a PHYSICAL action in [-max_action, +max_action].
        Replay buffer must store the unit-scale action (use store_action()).
        """
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            if deterministic:
                a_unit = self.actor.get_deterministic_action(s)
            else:
                a_unit, _ = self.actor.sample(s)
        a_unit = a_unit.cpu().numpy()[0]
        return a_unit * self.max_action      # → physical units (N)

    def to_unit(self, physical_action):
        """Convert physical action (N) to unit-scale [-1, +1] for buffer storage."""
        return np.asarray(physical_action) / self.max_action

    def update(self, replay_buffer, batch_size=256):
        """
        replay_buffer is expected to contain UNIT-SCALE actions in [-1, +1].
        """
        s, a, r, s2, d = replay_buffer.sample(batch_size)

        # ── Critic update ─────────────────────────────────────────────────
        with torch.no_grad():
            a2, logp_a2  = self.actor.sample(s2)            # unit-scale
            q1_t, q2_t   = self.critic_target(s2, a2)
            q_target     = torch.min(q1_t, q2_t) - self.alpha.detach() * logp_a2
            y            = r + (1.0 - d) * self.gamma * q_target

        q1, q2       = self.critic(s, a)                    # a is unit-scale
        critic_loss  = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_opt.step()

        # ── Actor update ──────────────────────────────────────────────────
        a_new, logp  = self.actor.sample(s)                 # unit-scale
        q1_new, q2_new = self.critic(s, a_new)
        q_new        = torch.min(q1_new, q2_new)

        actor_loss   = (self.alpha.detach() * logp - q_new).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_opt.step()

        # ── Entropy (alpha) update ────────────────────────────────────────
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # ── Soft target update ────────────────────────────────────────────
        for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss':  actor_loss.item(),
            'alpha':       self.alpha.item(),
        }

    def save(self, path):
        torch.save({
            'actor':          self.actor.state_dict(),
            'critic':         self.critic.state_dict(),
            'critic_target':  self.critic_target.state_dict(),
            'log_alpha':      self.log_alpha.item(),
            'max_action':     self.max_action,
        }, path)
        print(f"[SAC] Model saved → {path}")

    def load(self, path):
        ckpt = torch.load(path, map_location=device)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.critic_target.load_state_dict(ckpt['critic_target'])
        self.log_alpha = torch.tensor(
            ckpt['log_alpha'], requires_grad=True, device=device)
        if 'max_action' in ckpt:
            self.max_action = ckpt['max_action']
        print(f"[SAC] Model loaded ← {path}")
