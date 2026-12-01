"""Cross-entropy method (derivative-free, population based) on the goal.

Per prefix and label: Gaussian over the goal initialised at the box centre with std = box half-width / 2,
POP samples per iteration, the ELITE best refit mean and std (floor 0.5 mm), ITERS iterations; the best sample
ever seen is returned. Not incremental.
"""
import torch

from CLEAVER_OPTIMIZED.goal_inversion import common as C

POP, ELITE, ITERS, SEED = 64, 8, 10, 0


@torch.no_grad()
def invert(model, ep, space, ctx):
    lo, hi = space.box_n()
    floor = 0.0005 * 2 / (space.hi - space.lo)
    gen = torch.Generator(device=lo.device).manual_seed(SEED)
    B = len(ep["keys"])
    est = {}
    with C.Timer() as tm:
        for n in ctx["ns"]:
            mean = ((lo + hi) / 2).expand(B, 2, 2).clone()
            std = ((hi - lo) / 4).expand(B, 2, 2).clone()
            best_l = torch.full((B, 2), float("inf"), device=lo.device)
            best_x = mean.clone()
            for _ in range(ITERS):
                pts = mean[:, :, None] + std[:, :, None] * torch.randn(B, 2, POP, 2, device=lo.device, generator=gen)
                pts = C.clamp_box(space, pts)
                L = C.points_loss(model, ep, pts, [n])[..., 0]  # [B, 2, POP]
                val, idx = L.topk(ELITE, dim=2, largest=False)
                elite = torch.gather(pts, 2, idx[..., None].expand(-1, -1, -1, 2))
                better = val[..., 0] < best_l
                best_l = torch.where(better, val[..., 0], best_l)
                best_x = torch.where(better[..., None], elite[:, :, 0], best_x)
                mean, std = elite.mean(2), torch.maximum(elite.std(2), floor)
            l, goal_n, _ = C.pick(best_l[..., None], best_x[:, :, None])
            est[n] = (l.cpu().numpy(), space.to_m(goal_n))
    return dict(est=est, prof=None, seconds=tm.s, rollouts_per_episode=2 * POP * ITERS * len(ctx["ns"]))
