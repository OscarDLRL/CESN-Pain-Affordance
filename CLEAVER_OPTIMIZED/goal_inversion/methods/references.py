"""Reference rows, not inversions of the goal: only SAFE/PAIN is inverted, the goal is given.

true_goal       goal = simulator goal (upper bound: what the label inversion can do with a perfect goal)
perceived_goal  goal = perception on the reference image (the deployed pipeline)
"""
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C


def _fixed(model, ep, space, ctx, goal_n):
    with C.Timer() as tm:
        L = C.points_loss(model, ep, goal_n[:, None, None].expand(-1, 2, 1, 2).contiguous(), range(1, C.T + 1))[:, :, 0]
    prof = L.permute(0, 2, 1).cpu().numpy()  # [B, T, 2]
    goal_m = space.to_m(goal_n)
    est = {n: (prof[:, n - 1].argmin(1), goal_m) for n in ctx["ns"]}
    return dict(est=est, prof=prof, seconds=tm.s, rollouts_per_episode=2)


def true_goal(model, ep, space, ctx):
    return _fixed(model, ep, space, ctx, ep["xyn"])


def perceived_goal(model, ep, space, ctx):
    return _fixed(model, ep, space, ctx, torch.as_tensor(ctx["perceived"]))
