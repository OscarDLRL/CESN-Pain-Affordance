"""MAP inversion: the grid loss plus a Gaussian prior centred on the perceived goal,

    loss(label, g) + lam * |g - g_perceived|^2      (g in normalised units)

lam = 0 is the grid without perception; lam -> inf is the deployed pipeline (perceived goal fixed). lam is
chosen on the validation set (lowest goal error averaged over the prefixes), then frozen for test / off-grid.
"""
import numpy as np

from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import grid

LAMS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def _penalty(cand_n, perceived, lam):
    return lam * (cand_n[None] - perceived[:, None]).square().sum(-1)[:, None]  # [B, 1, J]


def select(model, ep, space, ctx):
    """lam on validation. Returns (lam, table rows)."""
    L, cand_n, _ = grid.grid_history(model, ep, space)
    table = []
    for lam in LAMS:
        est, _ = grid.from_history(L, cand_n, space, ctx["ns"], _penalty(cand_n, ctx["perceived"], lam))
        errs = [np.linalg.norm(g - ep["xy"], axis=1).mean() * 1000 for _, g in est.values()]
        accs = [100 * np.mean(l == ep["label"]) for l, _ in est.values()]
        table.append(dict(lam=lam, mean_goal_err_mm=float(np.mean(errs)), mean_acc=float(np.mean(accs))))
    best = min(table, key=lambda r: (r["mean_goal_err_mm"], -r["mean_acc"]))
    return best["lam"], table


def invert(model, ep, space, ctx):
    with C.Timer() as tm:
        L, cand_n, _ = grid.grid_history(model, ep, space)
        est, prof = grid.from_history(L, cand_n, space, ctx["ns"], _penalty(cand_n, ctx["perceived"], ctx["lam"]))
    return dict(est=est, prof=prof, seconds=tm.s, rollouts_per_episode=2 * len(cand_n), lam=ctx["lam"])
