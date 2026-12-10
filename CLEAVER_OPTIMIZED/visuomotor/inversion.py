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


# ------------------------------------------------------------------ amortised + joint continuous inversion
# (professor's suggestion, 2026-12-10): instead of 2 labels x 3 x 3 starts = 18 L-BFGS runs per episode,
#  (a) a linear inverse map (ridge readout from the hidden states, run with a neutral context, to [action, goal])
#      gives one initial guess, and
#  (b) the action is a continuous variable alpha in (0, 1) (context one-hot -> [1 - alpha, alpha]) optimised jointly
#      with the goal by L-BFGS from that single start; label = alpha > 0.5.
# The cost no longer depends on the number of labels or starts, and the context is one continuous vector.
INV_MAP_RIDGES = (1e-2, 1e-1, 1.0, 10.0, 100.0)
MOD_SETS = (("z",), ("q",), ("z", "q"))
ALPHA_CLIP = 0.05


def _states(model, c, T, obs, n):
    """Hidden states [B, T, H] of a rollout (CESN reservoir state or GRU/LSTM hidden state)."""
    if isinstance(model, torch.nn.Module):
        return model.run(c, T, obs, n=n, collect=True)
    return model.run(c, T, obs, n=n, collect=True)[..., 1 + model.C:]


def _soft_context(alpha, static_n, goal_n):
    """Context with a continuous action: [1 - alpha, alpha, z_static, goal] (one-hot at alpha = 0 / 1)."""
    return torch.cat([torch.stack([1 - alpha, alpha], -1), static_n, goal_n], -1)


def _neutral(ep, idx=None):
    st = ep["static_n"] if idx is None else ep["static_n"][idx]
    B = len(st)
    return _soft_context(st.new_full((B,), 0.5), st, st.new_zeros(B, 2))


@torch.no_grad()
def fit_inverse(model, tr, va, mod_sets=MOD_SETS, ridges=INV_MAP_RIDGES):
    """Linear inverse maps (one per observed-modality set): ridge readout [1; h_t] -> [label, goal_n], fitted on all
    steps of the training episodes run with the neutral context while the observed modalities are fed back. Ridge
    chosen on validation (mean squared error of [label, goal_n] over all steps). Stored in model.inverse."""
    model.inverse = {}
    T = tr["zn"].shape[1]

    def design(d, mods):
        H = _states(model, _neutral(d), T, _obs(d, mods), T)
        X = torch.cat([H.new_ones(*H.shape[:2], 1), H], -1).reshape(-1, H.shape[-1] + 1).double()
        y = torch.cat([torch.as_tensor(d["label"], device=H.device, dtype=H.dtype)[:, None], d["xyn"]], -1)
        return X, y[:, None].expand(-1, T, -1).reshape(-1, 3).double()

    for mods in mod_sets:
        X, Y = design(tr, mods)
        Xv, Yv = design(va, mods)
        G, R = X.T @ X, X.T @ Y
        best = None
        for lam in ridges:
            A = G.clone()
            A.diagonal()[1:] += lam
            W = torch.linalg.solve(A, R)
            err = float((Xv @ W - Yv).square().mean())
            if best is None or err < best[0]:
                best = (err, lam, W.float())
        model.inverse[mods] = dict(W=best[2], ridge=best[1], val_mse=best[0])
    return model


@torch.no_grad()
def inverse_guess(model, ep, modalities, n, space):
    """Initial guess from the inverse map after n observed steps: alpha [B] (clipped), goal_n [B, 2] (in the box)."""
    H = _states(model, _neutral(ep), n, _obs(ep, modalities), n)[:, n - 1]
    out = torch.cat([H.new_ones(len(H), 1), H], -1) @ model.inverse[tuple(modalities)]["W"]
    return out[:, 0].clamp(ALPHA_CLIP, 1 - ALPHA_CLIP), clamp_box_shrink(space, out[:, 1:])


def clamp_box_shrink(space, x):
    lo, hi = space.box_n()
    mid, half = (hi + lo) / 2, (hi - lo) / 2
    return mid + half * ((x - mid) / half).clamp(-0.98, 0.98)


def _joint(model, ep, space, modalities, n, every, a0, g0, iters):
    """L-BFGS on (alpha, goal) jointly from one start per episode. Returns alpha [B], goal_n [B, 2], evaluations."""
    obs = _obs(ep, modalities)
    lo, hi = space.box_n()
    mid, half = (hi + lo) / 2, (hi - lo) / 2
    ua = torch.logit(a0.clamp(ALPHA_CLIP, 1 - ALPHA_CLIP)).clone().requires_grad_(True)
    ug = torch.atanh(((g0 - mid) / half).clamp(-0.999, 0.999)).clone().requires_grad_(True)
    evals = [0]
    if iters > 0:
        opt = torch.optim.LBFGS([ua, ug], lr=1, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            c = _soft_context(torch.sigmoid(ua), ep["static_n"], mid + half * torch.tanh(ug))
            loss = prefix_loss(model.run(c, n, obs, n=n, every=every), obs, n, every).sum()
            loss.backward()
            evals[0] += 1
            return loss

        opt.step(closure)
    return torch.sigmoid(ua).detach(), (mid + half * torch.tanh(ug)).detach(), evals[0]


def joint(model, ep, space, ns, modalities, every=1, iters=10, init="inverse"):
    """Amortised + joint continuous inversion. init='inverse': start from the inverse map (single start);
    init='center': alpha = 0.5 at the centre of the box (no inverse map). iters=0: the inverse map alone."""
    t0 = _timer()
    est, alpha, evals, updates = {}, {}, 0, 0
    lo, hi = space.box_n()
    for n in sorted(ns):
        if init == "inverse":
            a0, g0 = inverse_guess(model, ep, modalities, n, space)
        else:
            B = len(ep["keys"])
            a0 = ep["static_n"].new_full((B,), 0.5)
            g0 = ((hi + lo) / 2).expand(B, 2).clone()
        a, g, k = _joint(model, ep, space, modalities, n, every, a0, g0, iters)
        evals += k
        updates += n * (1 + 3 * k)  # guess rollout + forward/backward per evaluation, one row per episode
        lab = (a > 0.5).long()
        est[n] = (lab.cpu().numpy(), space.to_m(g))
        alpha[n] = a.cpu().numpy()
    return dict(est=est, alpha=alpha, seconds=_timer() - t0, updates=updates, evaluations=evals)


METHODS.update({
    "inverse": lambda *a, **k: joint(*a, **{**k, "iters": 0, "init": "inverse"}),
    "joint_center": lambda *a, **k: joint(*a, **{**k, "init": "center"}),
    "inverse_joint": lambda *a, **k: joint(*a, **{**k, "init": "inverse"}),
})
