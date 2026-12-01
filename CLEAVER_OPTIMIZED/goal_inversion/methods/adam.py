"""Gradient descent (Adam) on the goal, through the reservoir rollout (back-propagation through time).

Per prefix: 9 starts (3 x 3 lattice over the search box) x 2 labels, ITERS Adam steps, goal clamped to the box;
the best start per label is kept and the label with the lower loss wins. Adam is element-wise, so the summed
loss optimises every (episode, label, start) independently. Not incremental (no stop rule).
"""
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C

ITERS, LR = 60, 0.05  # LR in normalised units (1 unit ~ half the fitting range, ~60 mm)


def invert(model, ep, space, ctx):
    est = {}
    with C.Timer() as tm:
        for n in ctx["ns"]:
            x0 = C.starts(space, ep)
            B, _, S, _ = x0.shape
            lab, static, y = C.grad_rows(ep, x0)
            x = x0.reshape(-1, 2).clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=LR)
            for _ in range(ITERS):
                opt.zero_grad(set_to_none=True)
                C.rollout(model, lab, x, static, y[:, :n], n).sum().backward()
                opt.step()
                with torch.no_grad():
                    x.copy_(C.clamp_box(space, x))
            with torch.no_grad():
                L = C.rollout(model, lab, x, static, y[:, :n], n).view(B, 2, S)
                l, goal_n, _ = C.pick(L, x.detach().view(B, 2, S, 2))
            est[n] = (l.cpu().numpy(), space.to_m(goal_n))
    S = 9
    return dict(est=est, prof=None, seconds=tm.s, rollouts_per_episode=2 * S * (ITERS + 1) * len(ctx["ns"]))
