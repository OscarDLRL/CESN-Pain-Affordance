"""Inversion of the 4-D continuous context theta = [s, reach, goal_x, goal_y] (network weights fixed).

Loss: mean squared one-step prediction error of the observed modalities on the observed prefix (prefix_loss).
theta is parametrised as box centre + half width * tanh(u), so every method stays inside the search box.

  inverse        linear inverse map: ridge readout [1; h_n] -> theta_n from the hidden state after n observed steps,
                 the network run with a neutral context (theta = 0) while the observations are fed back. One rollout.
  inverse_lbfgs  L-BFGS on theta from the inverse-map guess (one start per episode)
  center_lbfgs   L-BFGS from the centre of the box (one start, no inverse map)
  multistart     L-BFGS from 2^4 = 16 starts (+-0.5 on every axis); the start with the lowest final loss wins
  grid           exhaustive grid (reference): s 11 values, reach 6 values, goal 10 mm; cost grows exponentially
                 with the context dimension

Cost: wall time, loss evaluations and reservoir state updates per episode (rollout rows x steps; a backward pass
counted as two forward passes).
"""
import itertools
import time

import numpy as np
import torch

from CLEAVER_OPTIMIZED.continuous.model import prefix_loss, theta_context

INV_MAP_RIDGES = (1e-2, 1e-1, 1.0, 10.0, 100.0)
MOD_SETS = (("z",), ("q",), ("z", "q"))
GRID = dict(s=11, reach=6, goal_step=0.010)


def _timer():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def obs_of(ep, modalities, idx=None):
    sel = (lambda x: x) if idx is None else (lambda x: x[idx])
    return {m: sel(ep["zn"] if m == "z" else ep["qn"]) for m in modalities}


def _states(model, c, T, obs, n):
    if isinstance(model, torch.nn.Module):
        return model.run(c, T, obs, n=n, collect=True)
    return model.run(c, T, obs, n=n, collect=True)[..., 1 + model.C:]


def _neutral(ep):
    st = ep["static_n"]
    return theta_context(st.new_zeros(len(st), 4), st)


@torch.no_grad()
def fit_inverse(model, tr, va, mod_sets=MOD_SETS, ridges=INV_MAP_RIDGES):
    """One linear inverse map per observed-modality set, fitted on every step of the training episodes (so one map
    serves every prefix length); ridge chosen on validation. Stored in model.inverse."""
    model.inverse = {}
    T = tr["zn"].shape[1]

    def design(d, mods):
        H = _states(model, _neutral(d), T, obs_of(d, mods), T)
        X = torch.cat([H.new_ones(*H.shape[:2], 1), H], -1).reshape(-1, H.shape[-1] + 1).double()
        return X, d["theta_n"][:, None].expand(-1, T, -1).reshape(-1, 4).double()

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


def _inside(box, x, shrink=0.98):
    mid, half = (box.box_hi + box.box_lo) / 2, (box.box_hi - box.box_lo) / 2
    return mid + half * ((x - mid) / half).clamp(-shrink, shrink)


@torch.no_grad()
def inverse_guess(model, ep, modalities, n, box):
    H = _states(model, _neutral(ep), n, obs_of(ep, modalities), n)[:, n - 1]
    out = torch.cat([H.new_ones(len(H), 1), H], -1) @ model.inverse[tuple(modalities)]["W"]
    return _inside(box, out)


def batched_lbfgs(fg, u0, iters, history=10, c1=1e-4, max_trials=10, tol_grad=1e-7, tol_change=1e-9):
    """L-BFGS on B INDEPENDENT problems at once, each with its own curvature memory, step size and stopping, so the
    result of a problem does not depend on the others in the batch (same as solving it alone).

    fg(u_rows, rows) -> (losses [len(rows)], gradients [len(rows), D]) for the problems `rows` at points u_rows.
    Direction: two-loop recursion per problem (history pairs with s.y > 0, initial scaling s.y / y.y). Step:
    backtracking line search per problem (Armijo, c1), starting at 1 (first iteration min(1, 1/|g|_1), as PyTorch).
    A problem stops after `iters` iterations or when max|g| < tol_grad or the loss change < tol_change; only the
    unfinished problems are evaluated. Returns u [B, D] and the number of loss+gradient evaluations per problem [B].
    """
    B, Dm = u0.shape
    dev = u0.device
    u = u0.detach().clone()
    all_rows = torch.arange(B, device=dev)
    f, g = fg(u, all_rows)
    evals = torch.ones(B, device=dev)
    S = u.new_zeros(B, history, Dm)
    Y = u.new_zeros(B, history, Dm)
    rho = u.new_zeros(B, history)
    used = torch.zeros(B, history, dtype=torch.bool, device=dev)
    head = torch.zeros(B, dtype=torch.long, device=dev)      # next slot (ring buffer, oldest overwritten)
    it = torch.zeros(B, dtype=torch.long, device=dev)
    active = g.abs().amax(1) > tol_grad
    for _ in range(iters):
        if not active.any():
            break
        A = active.nonzero().squeeze(1)
        gA = g[A]
        # two-loop recursion, newest to oldest
        q = -gA
        order = [(head[A] - 1 - j) % history for j in range(history)]
        alphas = []
        for j in order:
            ok = used[A, j]
            s_j, y_j = S[A, j], Y[A, j]
            al = torch.where(ok, rho[A, j] * (s_j * q).sum(1), torch.zeros_like(q[:, 0]))
            q = q - al[:, None] * y_j
            alphas.append((j, al, ok))
        last = (head[A] - 1) % history
        sl, yl, okl = S[A, last], Y[A, last], used[A, last]
        gamma = torch.where(okl, (sl * yl).sum(1) / (yl * yl).sum(1).clamp_min(1e-20), torch.ones_like(q[:, 0]))
        r = gamma[:, None] * q
        for j, al, ok in reversed(alphas):
            be = torch.where(ok, rho[A, j] * (Y[A, j] * r).sum(1), torch.zeros_like(r[:, 0]))
            r = r + (al - be)[:, None] * S[A, j]
        d = r
        gd = (gA * d).sum(1)
        bad = gd >= 0                                            # not a descent direction: reset to -g
        if bad.any():
            d[bad] = -gA[bad]
            gd = (gA * d).sum(1)
            used[A[bad]] = False
        first = it[A] == 0
        t = torch.where(first, (1.0 / gA.abs().sum(1)).clamp(max=1.0), torch.ones_like(gd))
        # backtracking (Armijo) per problem; only the problems not yet accepted are re-evaluated
        f_new, g_new = f[A].clone(), gA.clone()
        accepted = torch.zeros(len(A), dtype=torch.bool, device=dev)
        pend = torch.arange(len(A), device=dev)
        for _trial in range(max_trials):
            rows = A[pend]
            ft, gt = fg(u[rows] + t[pend, None] * d[pend], rows)
            evals[rows] += 1
            ok = ft <= f[rows] + c1 * t[pend] * gd[pend]
            done = pend[ok]
            f_new[done], g_new[done] = ft[ok], gt[ok]
            accepted[done] = True
            pend = pend[~ok]
            if len(pend) == 0:
                break
            t[pend] = t[pend] / 2
        # problems whose line search failed keep their point and stop
        acc = accepted
        rows = A[acc]
        step = t[acc, None] * d[acc]
        u_new = u[rows] + step
        y = g_new[acc] - g[rows]
        sy = (step * y).sum(1)
        keep = sy > 1e-10
        slot = head[rows]
        kr, ks = rows[keep], slot[keep]
        S[kr, ks], Y[kr, ks], rho[kr, ks] = step[keep], y[keep], 1.0 / sy[keep]
        used[kr, ks] = True
        head[kr] = (head[kr] + 1) % history
        change = (f[rows] - f_new[acc]).abs()
        u[rows], f[rows], g[rows] = u_new, f_new[acc], g_new[acc]
        it[A] += 1
        stop = torch.zeros(B, dtype=torch.bool, device=dev)
        stop[A[~acc]] = True
        stop[rows[(g[rows].abs().amax(1) <= tol_grad) | (change < tol_change)]] = True
        active = active & ~stop
    return u, evals


def _lbfgs(model, ep, box, modalities, n, every, x0, iters, rows=None, fixed=None):
    """L-BFGS on theta x0 [R, 4] (R = B x starts; rows maps each row to its episode). Every row is an independent
    problem with its own L-BFGS state (batched_lbfgs), so a result does not depend on the batch. Returns final
    losses [R], theta [R, 4], mean loss+gradient evaluations per problem."""
    idx = torch.arange(len(x0), device=x0.device) if rows is None else rows
    static = ep["static_n"][idx]
    obs = obs_of(ep, modalities, idx)
    mid, half = (box.box_hi + box.box_lo) / 2, (box.box_hi - box.box_lo) / 2
    u0 = torch.atanh(((x0 - mid) / half).clamp(-0.999, 0.999))

    def fg(u_rows, r):
        with torch.enable_grad():
            u_rows = u_rows.detach().requires_grad_(True)
            o = {m: v[r] for m, v in obs.items()}
            pred = model.run(theta_context(mid + half * torch.tanh(u_rows), static[r]), n, o, n=n, every=every)
            L = prefix_loss(pred, o, n, every)
            (gr,) = torch.autograd.grad(L.sum(), u_rows)
        if fixed is not None:  # dimensions held fixed (not optimised): zero gradient
            gr = gr * (~fixed).float()
        return L.detach(), gr

    if iters > 0:
        u, ev = batched_lbfgs(fg, u0, iters)
        evals = float(ev.mean())
    else:
        u, evals = u0, 0.0
    with torch.no_grad():
        x = mid + half * torch.tanh(u)
        L = prefix_loss(model.run(theta_context(x, static), n, obs, n=n, every=every), obs, n, every)
    return L, x.detach(), evals


def invert(model, ep, box, ns, modalities, method="inverse_lbfgs", iters=10, every=1, fix=None):
    """Returns {est: {n: theta_n [B, 4] tensor}, seconds, evaluations, updates (per episode)}.
    fix: {dimension: values [B] (normalised)} held fixed instead of inferred (ablations, e.g. the reach speed)."""
    t0 = _timer()
    B = len(ep["keys"])
    est, evals, updates = {}, 0, 0
    for n in sorted(ns):
        if method == "grid":
            est[n] = grid(model, ep, box, n, modalities, every)
            updates += grid_size(box) * n
            continue
        if method in ("inverse", "inverse_lbfgs"):
            x0 = inverse_guess(model, ep, modalities, n, box)
            updates += n
            rows = None
        elif method == "center_lbfgs":
            x0 = ((box.box_hi + box.box_lo) / 2).expand(B, 4).clone()
            rows = None
        elif method == "multistart":
            st = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=4)), device=box.box_lo.device)
            x0 = _inside(box, st).repeat(B, 1)
            rows = torch.arange(B, device=x0.device).repeat_interleave(len(st))
        else:
            raise ValueError(method)
        it = 0 if method == "inverse" else iters
        fixed = None
        if fix:
            x0 = x0.clone()
            fixed = torch.zeros(4, dtype=torch.bool, device=x0.device)
            for dim, val in fix.items():
                v = torch.as_tensor(val, dtype=x0.dtype, device=x0.device)
                x0[:, dim] = v if v.dim() == 0 else (v if rows is None else v[rows])
                fixed[dim] = True
        L, x, k = _lbfgs(model, ep, box, modalities, n, every, x0, it, rows, fixed)
        S = len(x) // B
        if S > 1:
            j = L.view(B, S).argmin(1)
            x = x.view(B, S, 4)[torch.arange(B), j]
        evals += k
        updates += S * n * (3 * k + 1)
        est[n] = x
    return dict(est=est, seconds=_timer() - t0, evaluations=evals, updates=updates)


def grid_points(box):
    s = torch.linspace(-1, 1, GRID["s"])
    r = torch.linspace(-1, 1, GRID["reach"])
    lo = box.lo_m[2:] - box.MARGIN_GOAL
    hi = box.hi_m[2:] + box.MARGIN_GOAL
    gx = np.arange(lo[0], hi[0] + 1e-9, GRID["goal_step"])
    gy = np.arange(lo[1], hi[1] + 1e-9, GRID["goal_step"])
    g = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    gn = box.to_n(np.c_[np.zeros((len(g), 2)), g])[:, 2:].cpu()
    pts = [torch.cat([torch.tensor([a, b]).expand(len(gn), 2), gn], 1) for a in s for b in r]
    return torch.cat(pts).float().to(box.box_lo.device)


def grid_size(box):
    return len(grid_points(box))


@torch.no_grad()
def grid(model, ep, box, n, modalities, every=1, chunk=8192):
    P = grid_points(box)
    B = len(ep["keys"])
    best = torch.full((B,), float("inf"), device=P.device)
    arg = torch.zeros(B, 4, device=P.device)
    for b in range(B):
        obs1 = obs_of(ep, modalities, [b])
        for i in range(0, len(P), chunk):
            x = P[i:i + chunk]
            obs = {m: v.expand(len(x), -1, -1) for m, v in obs1.items()}
            L = prefix_loss(model.run(theta_context(x, ep["static_n"][[b]].expand(len(x), -1)), n, obs, n=n,
                                      every=every), obs, n, every)
            v, j = L.min(0)
            if v < best[b]:
                best[b], arg[b] = v, x[j]
    return arg
