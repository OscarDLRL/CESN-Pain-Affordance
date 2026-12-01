"""Coarse-to-fine grid, per prefix and per label: 20 mm over the search box, then +-20 mm at 5 mm around the
best point, then +-5 mm at 1 mm. About 4x fewer rollouts than the 5 mm grid and 1 mm final resolution,
but not incremental (it is redone for every prefix), so no stop rule.
"""
import numpy as np
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C

STAGES = [(0.005, 4), (0.001, 5)]  # refinements (step m, half-width in steps): +-20 mm @ 5 mm, +-5 mm @ 1 mm
COARSE = 0.020


def _local(space, centre_n, step, half):
    """Points [B, 2, P, 2] (normalised) on a local metric grid around centre_n [B, 2, 2]."""
    o = np.arange(-half, half + 1) * step
    off_m = np.stack(np.meshgrid(o, o, indexing="ij"), -1).reshape(-1, 2)
    scale = 2 / (space.hi - space.lo)  # metres -> normalised
    off_n = torch.as_tensor(off_m, dtype=torch.float32, device=centre_n.device) * scale
    return centre_n[:, :, None] + off_n[None, None]


def invert(model, ep, space, ctx):
    ns = ctx["ns"]
    with C.Timer() as tm:
        coarse = space.to_n(space.grid_m(COARSE))
        L0 = C.points_loss(model, ep, coarse, ns)  # [B, 2, J, len(ns)]
        evals = 2 * len(coarse)
        est = {}
        for i, n in enumerate(ns):
            _, _, centre = C.pick(L0[..., i], coarse)
            for step, half in STAGES:
                pts = _local(space, centre, step, half)
                L = C.points_loss(model, ep, pts, [n])[..., 0]
                lab, goal_n, centre = C.pick(L, pts)
                evals += 2 * pts.shape[2]
            est[n] = (lab.cpu().numpy(), space.to_m(goal_n))
    return dict(est=est, prof=None, seconds=tm.s, rollouts_per_episode=evals)
