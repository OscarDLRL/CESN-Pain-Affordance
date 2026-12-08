"""Shared pieces of the goal-inversion study: data, the two architectures, rollout losses, metrics.

Forward model: the goal (grasp / potential damage position, XY on the table) is an explicit context input,
the true goal during fitting (teacher forced, same ridge readout as the deployed CESN).
Inverse model: SAFE/PAIN and the goal are both unknown at test time and inferred from the observed prefix.

Architectures (same reservoir weights, seed by seed; only the static rows of W_in are dropped in A2):
  A1_static     context [one-hot, z_static (128), goal (2)]   = deployed CESN context
  A2_goal_only  context [one-hot, goal (2)]                   the scene reaches the reservoir only through the
                                                               goal, so the dynamics must depend on it
Data: fit on the train split (6 grid positions), hyper-parameters (only the MAP prior weight) on validation
(1 position), reported on test (2 held-out grid positions) and off-grid (4 positions). Nothing is chosen on test.
"""
import os
import time

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments import genuine_generalisation as G

# CESN_AE_RUN selects another autoencoder (MM branch); its results go to their own folder, so the paper's
# results (default AE) are never overwritten.
AE_RUN = os.environ.get("CESN_AE_RUN", cfg.AE_RUN)
AE = cfg.OUT / "autoencoder" / AE_RUN
OUT = cfg.OUT / "final" / ("goal_inversion" if AE_RUN == cfg.AE_RUN else f"goal_inversion_{AE_RUN}")
K = cfg.OBS_EVERY
T = cfg.SEQ_LEN
NS = [1, 5, 10, 15, 23, 45, 67, 111, 222]  # prefix lengths (control steps) at which the inversion is evaluated
MARGIN = 0.02  # search region = fitting goals' bounding box +- 20 mm
EVAL_SETS = ("validation", "test", "offgrid")
ARCHS = ("A1_static", "A2_goal_only")


# ------------------------------------------------------------------ architectures
class GoalOnlyCESN(cesn.CESN):
    """A2: context [one-hot, goal]; readout still sees [1, one-hot, goal, r]."""

    @staticmethod
    def context(label, static, xy):
        one = torch.nn.functional.one_hot(label.long(), 2).float()
        return torch.cat([one, xy], -1)


def build(arch, dev, seed):
    w = cesn.random_weights(cfg.RESERVOIR_SIZE, seed, dev, cfg.STATIC_LATENT_DIM, cfg.DYNAMIC_LATENT_DIM)
    if arch == "A1_static":
        return cesn.CESN(w, cfg.SPECTRAL_RADIUS, cfg.LEAK_RATE, cfg.FEEDBACK_GAIN)
    if arch == "A2_goal_only":
        w["Win"] = torch.cat([w["Win"][:2], w["Win"][-2:]], 0)
        return GoalOnlyCESN(w, cfg.SPECTRAL_RADIUS, cfg.LEAK_RATE, cfg.FEEDBACK_GAIN)
    raise ValueError(arch)


# ------------------------------------------------------------------ data
class Space:
    """Goal coordinates: metres <-> the normalised [-1, 1] range of the fitting goals."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.lo_m, self.hi_m = lo.cpu().numpy().astype(np.float64), hi.cpu().numpy().astype(np.float64)

    def to_n(self, m):
        m = torch.as_tensor(m, dtype=torch.float32, device=self.lo.device)
        return 2 * (m - self.lo) / (self.hi - self.lo) - 1

    def to_m(self, n):
        n = n.detach().cpu().numpy() if torch.is_tensor(n) else np.asarray(n)
        return (n + 1) / 2 * (self.hi_m - self.lo_m) + self.lo_m

    def box_n(self):
        """Search box in normalised units (fitting range +- MARGIN)."""
        lo = self.to_n(self.lo_m - MARGIN)
        hi = self.to_n(self.hi_m + MARGIN)
        return lo, hi

    def grid_m(self, step):
        gx = np.arange(self.lo_m[0] - MARGIN, self.hi_m[0] + MARGIN + 1e-9, step)
        gy = np.arange(self.lo_m[1] - MARGIN, self.hi_m[1] + MARGIN + 1e-9, step)
        return np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)


def load(dev):
    s = cesn.load_latents(AE / "latents.h5")
    sets = dict(train=s["train"], validation=s["validation"], test=s["test"],
                offgrid=cesn.load_latent_set(AE / "latents_offgrid.h5"))
    perceived = {}
    for name, path in (("validation", cfg.RGB), ("test", cfg.RGB), ("offgrid", cfg.OFFGRID)):
        _, _, xv, err, _ = G.fold(sets["train"], sets[name], path, dev)  # homography fitted on train only
        perceived[name] = dict(xyn=xv, err_mm=err)
    _, lo, hi = cesn.normalize(sets, dev)  # train statistics (same as inside G.fold)
    return sets, perceived, Space(lo, hi)


# ------------------------------------------------------------------ rollouts
def rollout(model, label, xyn, static, y, n, keep=None, residuals=False):
    """Observed-prefix one-step loss of hypotheses (label [R], goal xyn [R, 2]) against observations y [R, T, D].

    Feedback = observed z_dynamic every K steps, the model's own prediction otherwise (deployed schedule).
    Returns the loss after prefix n [R]; with keep (sorted prefixes) a [R, len(keep)] history; with
    residuals=True the stacked residual vector [R, M] whose squared sum is the loss after prefix n.
    Differentiable in xyn.
    """
    c = model.context(label, static, xyn)
    base = c @ model.Win + model.bias
    const, qr = model._readout_parts(c)
    R = len(c)
    r, prev = c.new_zeros(R, model.n), c.new_zeros(R, qr.shape[1])
    sq, cnt, out, res = c.new_zeros(R), 0, [], []
    last = keep[-1] if keep else n
    keep = set(keep) if keep else set()
    for t in range(last):
        r = model._step(base, r, prev)
        yp = const + r @ qr
        if t % K == 0:
            e = yp - y[:, t]
            if residuals:
                res.append(e)
            sq = sq + e.square().mean(1)
            cnt += 1
            prev = y[:, t]
        else:
            prev = yp
        if (t + 1) in keep:
            out.append(sq / cnt)
    if residuals:
        e = torch.stack(res, 1)  # [R, cnt, D]
        return (e / (cnt * e.shape[-1]) ** 0.5).reshape(R, -1)
    return torch.stack(out, 1) if keep else sq / cnt


def rows(ep, P):
    """Episode and label index of rows ordered (episode, label, point): [B*2*P] each."""
    B, dev = len(ep["keys"]), ep["yn"].device
    return (torch.arange(B, device=dev).repeat_interleave(2 * P),
            torch.arange(2, device=dev).repeat_interleave(P).repeat(B))


@torch.no_grad()
def points_loss(model, ep, xyn, ns, chunk=8000):
    """Loss of every (episode, label, goal point) after each prefix in ns.
    xyn [B, 2, P, 2] normalised goals (or [P, 2], shared by all episodes and labels) -> [B, 2, P, len(ns)]."""
    B = len(ep["keys"])
    if xyn.dim() == 2:
        xyn = xyn[None, None].expand(B, 2, -1, -1)
    P = xyn.shape[2]
    b, lab = rows(ep, P)
    flat = xyn.reshape(-1, 2)
    out = torch.empty(len(b), len(ns), device=flat.device)
    for s in range(0, len(b), chunk):
        sl = slice(s, s + chunk)
        out[sl] = rollout(model, lab[sl], flat[sl], ep["static_n"][b[sl]], ep["yn"][b[sl]], None, keep=list(ns))
    return out.view(B, 2, P, len(ns))


def pick(L, xyn):
    """L [B, 2, P] losses of points xyn [B, 2, P, 2] (or [P, 2]) -> label_hat [B], goal_n [B, 2], best goal per label
    [B, 2, 2]. The label is the hypothesis with the lower loss at its best goal (profile over the goal)."""
    B = L.shape[0]
    if xyn.dim() == 2:
        xyn = xyn[None, None].expand(B, 2, -1, -1)
    best, j = L.min(2)
    per_label = torch.gather(xyn, 2, j[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    lab = best.argmin(1)
    return lab, per_label[torch.arange(B), lab], per_label


def grad_rows(ep, xyn):
    """Row-wise inputs for a differentiable rollout of goals xyn [B, 2, S, 2]."""
    B, _, S, _ = xyn.shape
    b, lab = rows(ep, S)
    return lab, ep["static_n"][b], ep["yn"][b]


# ------------------------------------------------------------------ metrics
def summarise(ep, space, n, label_hat, goal_m, seconds=None, evals=None):
    """One summary row for prefix n."""
    lab = ep["label"]
    err = np.linalg.norm(goal_m - ep["xy"], axis=1) * 1000
    row = dict(n=n, acc=100 * float(np.mean(label_hat == lab)),
               goal_err_mm=float(err.mean()), goal_err_median_mm=float(np.median(err)),
               goal_err_p90_mm=float(np.percentile(err, 90)),
               goal_err_safe_mm=float(err[lab == 0].mean()), goal_err_pain_mm=float(err[lab == 1].mean()))
    if seconds is not None:
        row["seconds_per_episode"] = seconds / len(lab)
    if evals is not None:
        row["rollouts_per_episode"] = evals
    return row, err


def stop_metrics(Lprof, ep):
    """Deployed stop rule (tau, 2 consecutive, k = 5) on a label-profile history [B, T, 2]."""
    row = dict(first100_k5=G.first_all_correct(Lprof, ep["label"]))
    row.update(G.stop_rule(Lprof, ep))
    return row


@torch.no_grad()
def forecast(model, ep, space, label_hat, goal_m, n):
    """NRMSE of the rest of the trajectory, CESN autonomous after the n-step prefix (observations every K)."""
    dev = ep["yn"].device
    c = model.context(torch.as_tensor(label_hat, device=dev), ep["static_n"], space.to_n(goal_m))
    p = model.predict(c, T, ep["yn"][:, :n], K)
    return float((p[:, n:] - ep["yn"][:, n:]).double().square().mean().sqrt())


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.s = time.perf_counter() - self.t0


def starts(space, ep, per_axis=3):
    """Multi-start goals [B, 2, S, 2]: a per_axis x per_axis lattice inside the search box (no perception)."""
    lo, hi = space.box_n()
    f = (torch.arange(per_axis, device=lo.device, dtype=torch.float32) + 0.5) / per_axis
    gx, gy = lo[0] + f * (hi[0] - lo[0]), lo[1] + f * (hi[1] - lo[1])
    pts = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    return pts[None, None].expand(len(ep["keys"]), 2, -1, -1).clone()


def clamp_box(space, xyn):
    lo, hi = space.box_n()
    return torch.maximum(torch.minimum(xyn, hi), lo)
