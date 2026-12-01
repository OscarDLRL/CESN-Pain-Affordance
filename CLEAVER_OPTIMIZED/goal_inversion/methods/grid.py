"""Exhaustive grid: every (SAFE/PAIN, goal) on a 5 mm grid over the search box, run incrementally.

One pass gives the loss of every hypothesis after every step, so the label profile (best goal per label)
is available online and the deployed stop rule applies unchanged. No perception is used.
"""
import numpy as np

from CLEAVER_OPTIMIZED.goal_inversion import common as C

STEP = 0.005


def grid_history(model, ep, space, step=STEP):
    cand_m = space.grid_m(step)
    cand_n = space.to_n(cand_m)
    L = C.points_loss(model, ep, cand_n, range(1, C.T + 1))  # [B, 2, J, T]
    return L, cand_n, cand_m


def from_history(L, cand_n, space, ns, penalty=None):
    """Estimates at every prefix in ns (+ optional per-candidate penalty [B, 1, J]) and the label profile."""
    est = {}
    for n in ns:
        Ln = L[..., n - 1] if penalty is None else L[..., n - 1] + penalty
        lab, goal_n, _ = C.pick(Ln, cand_n)
        est[n] = (lab.cpu().numpy(), space.to_m(goal_n))
    full = L if penalty is None else L + penalty[..., None]
    prof = full.min(2).values.permute(0, 2, 1).cpu().numpy()  # [B, T, 2]
    return est, prof


def invert(model, ep, space, ctx):
    with C.Timer() as tm:
        L, cand_n, _ = grid_history(model, ep, space)
        est, prof = from_history(L, cand_n, space, ctx["ns"])
    return dict(est=est, prof=prof, seconds=tm.s, rollouts_per_episode=2 * len(cand_n), candidates=len(cand_n))
