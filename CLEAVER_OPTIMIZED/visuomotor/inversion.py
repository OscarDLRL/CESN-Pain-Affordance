"""Context inversion of the visuomotor CESN: outcome (categorical) + goal (continuous), network weights fixed.

Only the observed modalities enter the loss (prefix_loss); the others are supplied by the CESN's own predictions.
The outcome is categorical: one hypothesis per outcome, each with its own continuous goal; the outcome is the
hypothesis with the lower loss at its best goal.

  grid       exhaustive 5 mm grid (the paper's method; reference). One incremental pass gives every prefix.
  adam       gradient descent (Adam, back-propagation through the prefix rollout), per prefix from STARTS
             (3 x 3 lattice) for each outcome, goal clamped to the search box.
  lbfgs      L-BFGS (strong Wolfe line search) on the same loss and starts; the goal is parametrised as
             box centre + half width * tanh(u) so it stays in the search box without clamping.
  adam_warm  online version: the goal of each outcome is tracked from one prefix to the next (warm start from
             the previous estimate, WARM_ITERS steps); the first prefix uses the cold start.

Cost is reported as wall time and as reservoir state updates per episode (rollout rows x steps; a backward pass
counted as two forward passes).
"""
import time

import numpy as np
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.visuomotor.model import prefix_loss

GRID_STEP = 0.005
ITERS, LR = 60, 0.05
WARM_ITERS = 15
PER_AXIS = 3


def _timer():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _obs(ep, modalities, idx=None):
    sel = (lambda x: x) if idx is None else (lambda x: x[idx])
    return {m: sel(ep["zn"] if m == "z" else ep["qn"]) for m in modalities}


@torch.no_grad()
def grid(model, ep, space, ns, modalities, every=1, chunk=6000):
    """Exhaustive (outcome, goal) grid. Returns {n: (label [B], goal_m [B, 2])}, seconds, state updates/episode."""
    t0 = _timer()
    cand_n = space.to_n(space.grid_m(GRID_STEP))
    P, B, last = len(cand_n), len(ep["keys"]), max(ns)
    b, lab = C.rows(ep, P)
    goals = cand_n.repeat(2 * B, 1)
    L = torch.empty(len(b), len(ns), device=goals.device)
    steps = torch.arange(last, device=goals.device)
    for s in range(0, len(b), chunk):
        sl = slice(s, s + chunk)
        c = model.context(lab[sl], ep["static_n"][b[sl]], goals[sl])
        obs = _obs(ep, modalities, b[sl])
        pred = model.run(c, last, obs, n=last, every=every)
        for j, n in enumerate(ns):
            L[sl, j] = prefix_loss(pred, obs, n, every)
    L = L.view(B, 2, P, len(ns))
    est = {}
    for j, n in enumerate(ns):
        l, g, _ = C.pick(L[..., j], cand_n)
        est[n] = (l.cpu().numpy(), space.to_m(g))
    return dict(est=est, seconds=_timer() - t0, updates=2 * P * last)


def _adam(model, ep, space, modalities, n, every, x0, iters):
    """Adam on goals x0 [B, 2, S, 2] (normalised) for prefix n. Returns losses [B, 2, S] and goals."""
    B, _, S, _ = x0.shape
    b, lab = C.rows(ep, S)
    static = ep["static_n"][b]
    obs = _obs(ep, modalities, b)
    x = x0.reshape(-1, 2).clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=LR)
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        pred = model.run(model.context(lab, static, x), n, obs, n=n, every=every)
        prefix_loss(pred, obs, n, every).sum().backward()
        opt.step()
        with torch.no_grad():
            x.copy_(C.clamp_box(space, x))
    with torch.no_grad():
        L = prefix_loss(model.run(model.context(lab, static, x), n, obs, n=n, every=every), obs, n, every)
    return L.view(B, 2, S), x.detach().view(B, 2, S, 2)


def _lbfgs(model, ep, space, modalities, n, every, x0, iters):
    """L-BFGS on goals x0 [B, 2, S, 2]. The summed loss of independent problems is one objective (its Hessian is
    block diagonal); returns losses [B, 2, S], goals and the number of loss evaluations (forward + backward)."""
    B, _, S, _ = x0.shape
    b, lab = C.rows(ep, S)
    static = ep["static_n"][b]
    obs = _obs(ep, modalities, b)
    lo, hi = space.box_n()
    mid, half = (hi + lo) / 2, (hi - lo) / 2
    u = torch.atanh(((x0.reshape(-1, 2) - mid) / half).clamp(-0.999, 0.999)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], lr=1, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    evals = [0]

    def closure():
        opt.zero_grad(set_to_none=True)
        x = mid + half * torch.tanh(u)
        loss = prefix_loss(model.run(model.context(lab, static, x), n, obs, n=n, every=every), obs, n, every).sum()
        loss.backward()
        evals[0] += 1
        return loss

    opt.step(closure)
    with torch.no_grad():
        x = mid + half * torch.tanh(u)
        L = prefix_loss(model.run(model.context(lab, static, x), n, obs, n=n, every=every), obs, n, every)
    return L.view(B, 2, S), x.detach().view(B, 2, S, 2), evals[0]


def lbfgs(model, ep, space, ns, modalities, every=1, iters=20):
    t0 = _timer()
    est, updates, evals = {}, 0, 0
    for n in sorted(ns):
        x0 = C.starts(space, ep, PER_AXIS)
        L, x, k = _lbfgs(model, ep, space, modalities, n, every, x0, iters)
        evals += k
        updates += 2 * x.shape[2] * n * (3 * k + 1)
        lab, g, _ = C.pick(L, x)
        est[n] = (lab.cpu().numpy(), space.to_m(g))
    return dict(est=est, seconds=_timer() - t0, updates=updates, evaluations=evals)


def adam(model, ep, space, ns, modalities, every=1, warm=False, iters=None):
    t0 = _timer()
    est, updates, prev, evals = {}, 0, None, 0
    for n in sorted(ns):
        if warm and prev is not None:
            x0, it = prev[:, :, None], WARM_ITERS
        else:
            x0, it = C.starts(space, ep, PER_AXIS), (iters or ITERS)
        L, x = _adam(model, ep, space, modalities, n, every, x0, it)
        S = x.shape[2]
        updates += 2 * S * n * (3 * it + 1)  # forward + backward per iteration, final evaluation
        evals += it
        lab, g, per_label = C.pick(L, x)
        prev = per_label  # [B, 2, 2]: best goal of each outcome, tracked to the next prefix
        est[n] = (lab.cpu().numpy(), space.to_m(g))
    return dict(est=est, seconds=_timer() - t0, updates=updates, evaluations=evals)


METHODS = {"grid": grid, "adam": adam, "lbfgs": lbfgs, "adam_warm": lambda *a, **k: adam(*a, warm=True, **k)}
