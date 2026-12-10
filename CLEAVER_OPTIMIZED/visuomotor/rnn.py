"""GRU / LSTM baseline (plan item 6): a fully trained recurrent network with the SAME interface as the visuomotor
CESN, so context inversion (L-BFGS through the rollout), autonomous forecast and the metrics run unchanged.

    input  x_t = [c (outcome one-hot, z_static, goal), v_{t-1}]      v = fed-back [z_d; q] (observed or own)
    cell   h_t = GRU(x_t, h_{t-1})   or   LSTM
    output y_t = W h_t + b  ->  [z_d(t), q(t)]

Training (back-propagation through time, Adam): every batch takes one of the three feedback conditions of the
CESN's modality-dropout regime with equal probability: both modalities observed (teacher forcing), only vision
observed (joints from the own prediction) or only joints observed; loss = MSE on both modalities at every step
(the targets of the CESN readout). Early stopping on the validation autonomous rollout (true context), checked every
EVAL_EVERY epochs. The hidden size is chosen so the trainable parameters are close to the CESN readout's
(GRU 256: 440 k, LSTM 224: 475 k, CESN 3000: 412 k).
"""
import copy
import time

import torch
from torch import nn

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.visuomotor.data import NQ, NZ
from CLEAVER_OPTIMIZED.visuomotor.model import MODALITIES, interval

HIDDEN = {"gru": 256, "lstm": 224}
LR, BATCH, MAX_EPOCHS, EVAL_EVERY, PATIENCE, CLIP = 1e-3, 32, 3000, 10, 10, 1.0
CONDITIONS = (("z", "q"), ("z",), ("q",))


class RNNBaseline(nn.Module):
    def __init__(self, kind, dev, seed, hidden=None, lr=LR, weight_decay=0.0):
        super().__init__()
        torch.manual_seed(seed)
        self.kind, self.H = kind, hidden or HIDDEN[kind]
        n_in = 2 + cfg.STATIC_LATENT_DIM + 2 + NZ + NQ
        self.cell = (nn.GRUCell if kind == "gru" else nn.LSTMCell)(n_in, self.H)
        self.out = nn.Linear(self.H, NZ + NQ)
        self.to(dev)
        self.dev, self.mods = dev, MODALITIES
        self.lr, self.wd = float(lr), float(weight_decay)
        self.config = dict(kind=kind, hidden=self.H, seed=seed, lr=self.lr, weight_decay=self.wd, batch=BATCH)

    @staticmethod
    def context(label, static_n, goal_n):
        one = nn.functional.one_hot(label.long(), 2).float()
        return torch.cat([one, static_n, goal_n], -1)

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def run(self, c, T, obs=None, n=0, every=1, collect=False):
        """Same contract as VisuomotorCESN.run: observed modalities fed back for t < n, own prediction otherwise."""
        obs = obs or {}
        B = len(c)
        h = c.new_zeros(B, self.H)
        state = h if self.kind == "gru" else (h, c.new_zeros(B, self.H))
        vz, vq = c.new_zeros(B, NZ), c.new_zeros(B, NQ)
        ez, eq = interval(every, "z"), interval(every, "q")
        out = []
        for t in range(T):
            state = self.cell(torch.cat([c, vz, vq], -1), state)
            h_t = state if self.kind == "gru" else state[0]
            y = self.out(h_t)
            out.append(h_t if collect else y)  # collect: hidden states (inverse map of the inversion)
            vz = obs["z"][:, t] if ("z" in obs and t < n and t % ez == 0) else y[:, :NZ]
            vq = obs["q"][:, t] if ("q" in obs and t < n and t % eq == 0) else y[:, NZ:]
        return torch.stack(out, 1)

    def fit(self, tr, va, log=print):
        """BPTT with early stopping on the validation autonomous rollout. Returns training seconds and epochs."""
        g = torch.Generator().manual_seed(int(self.config["seed"]))
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.wd)
        Y = torch.cat([tr["zn"], tr["qn"]], -1)
        c_all = self.context(torch.as_tensor(tr["label"], device=self.dev), tr["static_n"], tr["xyn"])
        Yv = torch.cat([va["zn"], va["qn"]], -1)
        cv = self.context(torch.as_tensor(va["label"], device=self.dev), va["static_n"], va["xyn"])
        T, N = Y.shape[1], len(Y)
        best, best_state, bad, ep = float("inf"), None, 0, 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ep in range(1, MAX_EPOCHS + 1):
            self.train()
            perm = torch.randperm(N, generator=g)
            for i in range(0, N, BATCH):
                idx = perm[i:i + BATCH].to(self.dev)
                cond = CONDITIONS[int(torch.randint(len(CONDITIONS), (1,), generator=g))]
                obs = {m: (tr["zn"] if m == "z" else tr["qn"])[idx] for m in cond}
                loss = (self.run(c_all[idx], T, obs, n=T) - Y[idx]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), CLIP)
                opt.step()
            if ep % EVAL_EVERY == 0:
                self.eval()
                with torch.no_grad():
                    v = float((self.run(cv, T) - Yv).square().mean())
                log(f"  {self.kind} epoch {ep}: train {loss.item():.4f} | validation autonomous {v:.4f}")
                if v < best:
                    best, best_state, bad = v, copy.deepcopy(self.state_dict()), 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        self.load_state_dict(best_state)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return dict(train_seconds=seconds, epochs=ep, best_validation_mse=best)
