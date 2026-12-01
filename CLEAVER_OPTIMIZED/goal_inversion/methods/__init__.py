"""Inversion methods. Each module exposes

    invert(model, ep, space, ctx) -> dict(
        est   = {n: (label_hat [B] int, goal_m [B, 2] metres)} for n in ctx["ns"],
        prof  = optional label-profile loss history [B, T, 2] (incremental methods only; gives the stop rule),
        seconds, rollouts_per_episode)

ctx: ns (prefixes), perceived (normalised perceived goal [B, 2] of this set), plus method parameters.
"""
METHODS = ("true_goal", "perceived_goal", "grid", "coarse_to_fine", "adam", "levenberg_marquardt", "cem", "map_prior")
