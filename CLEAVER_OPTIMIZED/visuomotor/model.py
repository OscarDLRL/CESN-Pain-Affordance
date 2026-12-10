"""Visuomotor CESN: one reservoir learns y(t) = [z_d(t); q(t)] (visual latent 128 + 9 robot joints = 137 values).

    context   c = [outcome one-hot (2), z_static (128), goal (2)]          (as the vision CESN)
    reservoir r_t = (1-a) r_{t-1} + a tanh(c Win + b + r_{t-1} W + v^z_{t-1} Wz + v^q_{t-1} Wq)
    readout   y_t = [1, one-hot, goal, r_t] Wout  ->  [z_d(t), q(t)]
Both modalities are fed back. At every step each modality feeds back its observation if it is observed at that
step, its own prediction otherwise; so the same network does autonomous generation (nothing observed),
cross-modal generation (one modality observed, the other generated) and context inversion (loss only on the
observed modalities). W, Win, Wz, bias are the reservoir of the vision CESN (same seed): with gain_q = 0 and only
z_d this IS the paper's CESN. Only Wout is trained (ridge, teacher forced on both modalities).
"""
import math

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.visuomotor.data import NQ, NZ

MODALITIES = ("z", "q")
PREFIX_FRACS = (0.1, 0.3, 0.5, 0.7)  # closed-loop training: observed share of each training episode


def interval(every, m):
    """Observation interval of modality m: every is one int for both, or a dict, e.g. {'z': 5, 'q': 1}
    (camera at 4 Hz, joint encoders at 20 Hz)."""
    return every.get(m, 1) if isinstance(every, dict) else int(every)


class _SparseRecurrent(torch.autograd.Function):
    """r @ W with W stored sparse (CSR), with a hand-written backward (PyTorch's own sparse backward is slow):
    forward (W^T r^T)^T with CSR W^T, backward dL/dr = g W^T = (W g^T)^T with CSR W. W itself is fixed."""

    @staticmethod
    def forward(ctx, r, Wt, W):
        ctx.W = W
        return torch.sparse.mm(Wt, r.T).T

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.W, g.T).T, None, None


class VisuomotorCESN:
    def __init__(self, dev, seed=cfg.SEED, n=cfg.RESERVOIR_SIZE, radius=cfg.SPECTRAL_RADIUS, leak=cfg.LEAK_RATE,
                 gain_z=cfg.FEEDBACK_GAIN, gain_q=1.0, mods=MODALITIES):
        w = cesn.random_weights(n, seed, dev, cfg.STATIC_LATENT_DIM, NZ)
        self.W, self.Win, self.bias = w["W"] * radius, w["Win"], w["bias"]
        self.Wz = w["Wf"] * gain_z
        wq = np.random.default_rng(seed + 2027).uniform(-0.5, 0.5, (NQ, n)).astype(np.float32) / math.sqrt(NQ)
        self.Wq = torch.tensor(wq, device=dev) * gain_q
        # unimodal ablation: a modality outside `mods` is neither fed back nor trained on (its readout columns are
        # fitted but never used); with mods=('z',) this is a vision-only CESN on the same reservoir
        self.mods = tuple(mods)
        if "z" not in self.mods:
            self.Wz = self.Wz * 0
        if "q" not in self.mods:
            self.Wq = self.Wq * 0
        self.n, self.leak, self.dev = n, float(leak), dev
        self.C = 4                    # readout sees [one-hot, goal]
        self.D = 1 + self.C + n       # readout features
        self.readout = None
        self.config = dict(seed=seed, n=n, radius=radius, leak=leak, gain_z=gain_z, gain_q=gain_q, mods=self.mods)

    # ------------------------------------------------------------------ context
    @staticmethod
    def context(label, static_n, goal_n):
        one = torch.nn.functional.one_hot(label.long(), 2).float()
        return torch.cat([one, static_n, goal_n], -1)

    @staticmethod
    def context_out(c):
        return torch.cat([c[:, :2], c[:, -2:]], -1)

    def trainable_parameters(self):
        return self.D * sum(NZ if m == "z" else NQ for m in self.mods)

    # ------------------------------------------------------------------ rollout
    def set_sparse(self, on=True):
        """Use the reservoir's sparsity (~5 % non-zero weights) in the recurrent product. Same results; faster for
        one episode at a time (online inversion) and large reservoirs, slower for large GPU batches."""
        self.W_sp = (self.W.T.contiguous().to_sparse_csr(), self.W.contiguous().to_sparse_csr()) if on else None
        return self

    def _recurrent(self, r):
        sp = getattr(self, "W_sp", None)
        return r @ self.W if sp is None else _SparseRecurrent.apply(r, *sp)

    def run(self, c, T, obs=None, n=0, every=1, collect=False):
        """Predictions [B, T, NZ+NQ] (features [B, T, D] if collect).

        obs: {'z': [B, >=n, NZ], 'q': [B, >=n, NQ]} with only the OBSERVED modalities. A modality is fed back
        from obs at steps t < n with t % interval(every, m) == 0, from the model's own prediction otherwise. Differentiable in
        c (gradient-based context inversion)."""
        obs = obs or {}
        B = len(c)
        r = c.new_zeros(B, self.n)
        vz, vq = c.new_zeros(B, NZ), c.new_zeros(B, NQ)
        base = c @ self.Win + self.bias
        co = torch.cat([c.new_ones(B, 1), self.context_out(c)], -1)
        ez, eq = interval(every, "z"), interval(every, "q")
        have = self.readout is not None
        if have:
            Wc, Wr = self.readout[:1 + self.C], self.readout[1 + self.C:]
            const = co @ Wc
        out = []
        for t in range(T):
            r = (1 - self.leak) * r + self.leak * torch.tanh(base + self._recurrent(r) + vz @ self.Wz + vq @ self.Wq)
            y = const + r @ Wr if have else None
            out.append(torch.cat([co, r], -1) if collect else y)
            sz = "z" in obs and t < n and t % ez == 0
            sq = "q" in obs and t < n and t % eq == 0
            # unobserved: own prediction (zeros before the first readout exists)
            vz = obs["z"][:, t] if sz else (y[:, :NZ] if have else vz.zero_())
            vq = obs["q"][:, t] if sq else (y[:, NZ:] if have else vq.zero_())
        return torch.stack(out, 1)

    @torch.no_grad()
    def fit(self, d, ridge=cfg.RIDGE, training="tf", rounds=1, sigma=0.1, label=None):
        """Ridge readout (true context; targets always the real z_d and q). Training regimes:
          tf           teacher forcing: both modalities fed back from the real values at every step (deployed CESN)
          tf_noise     teacher forcing with Gaussian noise (std sigma, normalised units) on the fed-back values
                       (as the feedback-noise augmentation of the CESN robot papers, Koulaeizadeh & Oztop 2024)
          closed_loop  teacher forcing, then `rounds` refits on the union of the teacher-forced features and features
                       generated with the model's OWN predictions (both modalities) after observing 10 / 30 / 50 / 70 %
                       of each training episode (forecast-training study of the vision paper; DAgger-style)
          modality_dropout  teacher forcing, then refits adding passes where one modality is withheld for the whole
                       episode and replaced by the model's own prediction (cross-modal use; MD1 of the MM folder)
          md_closed_loop    union of the two previous
          no_feedback  no output feedback at all (Wz = Wq = 0): the reservoir is driven by the context only, as in the
                       original CESN for movement primitives (Amirshirzad, Eren & Oztop); observations enter the
                       inversion only through the loss"""
        self.config.update(ridge=ridge, training=training, rounds=rounds)
        lab = torch.as_tensor(d["label"] if label is None else label, device=self.dev)
        c = self.context(lab, d["static_n"], d["xyn"])
        T = d["zn"].shape[1]
        both = self.mods
        tf = [(both, T)]
        loops = [(both, int(round(f * T))) for f in PREFIX_FRACS]
        # withhold one modality for the whole episode; a unimodal model withholds its only one (autonomous pass)
        drop = [((m,), T) for m in both] if len(both) == 2 else [((), T)]
        if training == "no_feedback":
            self.Wz, self.Wq = self.Wz * 0, self.Wq * 0
        self.readout = None
        if training == "tf_noise":
            g = torch.Generator(device=self.dev)
            g.manual_seed(int(self.config["seed"]))
            self._solve(d, c, tf, ridge, sigma=sigma, gen=g)
            return self
        self._solve(d, c, tf, ridge)
        extra = dict(closed_loop=loops, modality_dropout=drop, md_closed_loop=loops + drop).get(training)
        if extra is None and training not in ("tf", "no_feedback"):
            raise ValueError(training)
        for _ in range(rounds if extra else 0):
            self._solve(d, c, tf + extra, ridge)
        return self

    def _solve(self, d, c, blocks, ridge, sigma=0.0, gen=None):
        """Ridge solve on the union of feature blocks. Block (observed modalities, prefix): real feedback of the
        observed modalities for t < prefix, own prediction otherwise."""
        Y = torch.cat([d["zn"], d["qn"]], -1)
        G = torch.zeros(self.D, self.D, device=self.dev, dtype=torch.float64)
        H = torch.zeros(self.D, NZ + NQ, device=self.dev, dtype=torch.float64)
        T = Y.shape[1]
        for mods, n in blocks:
            for i in range(0, len(Y), 8):
                sl = slice(i, i + 8)
                obs = {"z": d["zn"][sl], "q": d["qn"][sl]}
                if sigma:
                    obs = {k: v + sigma * torch.randn(v.shape, generator=gen, device=v.device) for k, v in obs.items()}
                obs = {k: obs[k] for k in mods}
                f = self.run(c[sl], T, obs, n=n, collect=True).reshape(-1, self.D).double()
                G += f.T @ f
                H += f.T @ Y[sl].reshape(-1, NZ + NQ).double()
        G.diagonal().add_(ridge)
        G[0, 0] -= ridge  # bias not regularised
        readout = torch.linalg.solve(G, H).float()
        assert torch.isfinite(readout).all()
        self.readout = readout


def prefix_loss(pred, obs, n, every=1):
    """Inversion loss: mean over the observed modalities of their mean squared prediction error on the observed
    steps t < n (prediction made before the observation is fed back). pred [R, >=n, NZ+NQ] -> [R]."""
    steps = torch.arange(n, device=pred.device)
    total = 0
    for m in obs:
        seen = (steps % interval(every, m) == 0).float()
        p = pred[:, :n, :NZ] if m == "z" else pred[:, :n, NZ:]
        e = (p - obs[m][:, :n]).square().mean(2)
        total = total + (e * seen).sum(1) / seen.sum()
    return total / len(obs)
