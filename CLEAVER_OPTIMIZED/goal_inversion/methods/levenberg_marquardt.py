"""Levenberg-Marquardt on the goal (2 parameters), Jacobian by forward finite differences.

The loss is a sum of squared one-step residuals, so Gauss-Newton is natural; only forward rollouts are needed
(no back-propagation). Per prefix: 9 starts x 2 labels, ITERS iterations, damping mu x10 on a rejected step and
/3 on an accepted one; 4 rollouts per iteration (residual, 2 Jacobian columns, trial). Not incremental.
"""
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C

ITERS, EPS, MU0 = 15, 1e-3, 1e-2


@torch.no_grad()
def invert(model, ep, space, ctx):
    est = {}
    with C.Timer() as tm:
        for n in ctx["ns"]:
            x0 = C.starts(space, ep)
            B, _, S, _ = x0.shape
            lab, static, y = C.grad_rows(ep, x0)
            y = y[:, :n]
            res = lambda x: C.rollout(model, lab, x, static, y, n, residuals=True)  # noqa: E731
            x = x0.reshape(-1, 2).clone()
            r = res(x)
            cost = r.square().sum(1)
            mu = torch.full_like(cost, MU0)
            eye = torch.eye(2, device=x.device)
            for _ in range(ITERS):
                J = torch.stack([(res(x + EPS * e) - r) / EPS for e in eye], -1)  # [R, M, 2]
                A = J.transpose(1, 2) @ J
                g = (J.transpose(1, 2) @ r[..., None])[..., 0]
                D = torch.diag_embed(A.diagonal(dim1=1, dim2=2)) + 1e-9 * eye
                step = -torch.linalg.solve(A + mu[:, None, None] * D, g)
                xt = C.clamp_box(space, x + step)
                rt = res(xt)
                ct = rt.square().sum(1)
                ok = ct < cost
                x = torch.where(ok[:, None], xt, x)
                r = torch.where(ok[:, None], rt, r)
                cost = torch.where(ok, ct, cost)
                mu = torch.where(ok, mu / 3, mu * 10).clamp(1e-8, 1e8)
            l, goal_n, _ = C.pick(cost.view(B, 2, S), x.view(B, 2, S, 2))
            est[n] = (l.cpu().numpy(), space.to_m(goal_n))
    return dict(est=est, prof=None, seconds=tm.s, rollouts_per_episode=2 * 9 * (1 + 4 * ITERS) * len(ctx["ns"]))
