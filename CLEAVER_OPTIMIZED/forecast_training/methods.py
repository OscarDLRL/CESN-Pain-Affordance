"""Readout training regimes and context inversion for the forecast-training study.

All regimes share the reservoir (seeded weights, deployed radius / leak / feedback gain), the readout features
[1, one-hot, goal, r] and the ridge (cfg.RIDGE). Only the feedback used while collecting the training
features differs:

  tf           teacher forcing: feedback = real latent at every step (deployed CESN-Vision fit)
  tf_noise     teacher forcing with Gaussian noise of std sigma on the fed-back latent
  closed_loop  teacher forcing, then `rounds` refits on the union of teacher-forced features and features
               generated with the model's OWN predictions after an observed prefix (10, 30, 50, 70 % of each
               training episode); targets are always the real latents (DAgger-style)

Inversion: both labels x 9 goal starts (3 x 3 lattice over the search box), Adam on the goal through the
observed prefix (every step observed, one-step error), then an L-BFGS polish of the best goal per label.
The label whose goal has the lower prefix loss wins.
"""
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.goal_inversion import common as C

PREFIX_FRACS = (0.1, 0.3, 0.5, 0.7)
CHUNK = 16


def true_context(model, d):
    return model.context(torch.as_tensor(d["label"], device=d["yn"].device), d["static_n"], d["xyn"])


@torch.no_grad()
def features(model, c, y, n_obs=None, sigma=0.0, gen=None):
    """Readout features [B, T, D]. Feedback = real latent (+ noise) for t < n_obs (all t if None),
    the model's own prediction afterwards (requires a readout)."""
    B, T, Dy = y.shape
    r, prev = c.new_zeros(B, model.n), c.new_zeros(B, Dy)
    base = c @ model.Win + model.bias
    head = torch.cat([c.new_ones(B, 1), model.context_out(c)], -1)
    if n_obs is not None:
        const, qr = model._readout_parts(c)
    out = []
    for t in range(T):
        r = model._step(base, r, prev)
        out.append(torch.cat([head, r], -1))
        obs = y[:, t]
        if sigma:
            obs = obs + sigma * torch.randn(obs.shape, generator=gen, device=obs.device)
        prev = obs if n_obs is None or t < n_obs else const + r @ qr
    return torch.stack(out, 1)


@torch.no_grad()
def solve(model, d, blocks, ridge=cfg.RIDGE):
    """Ridge readout on the union of feature blocks. blocks: list of dicts of `features` kwargs."""
    y = d["yn"]
    c = true_context(model, d)
    G = torch.zeros((model.D, model.D), device=y.device, dtype=torch.float64)
    H = torch.zeros((model.D, y.shape[-1]), device=y.device, dtype=torch.float64)
    for kw in blocks:
        for i in range(0, len(y), CHUNK):
            f = features(model, c[i:i + CHUNK], y[i:i + CHUNK], **kw).reshape(-1, model.D).double()
            G += f.T @ f
            H += f.T @ y[i:i + CHUNK].reshape(-1, y.shape[-1]).double()
    G.diagonal().add_(ridge)
    G[0, 0] -= ridge
    readout = torch.linalg.solve(G, H).float()
    assert torch.isfinite(readout).all()
    model.readout = readout
    return model


def fit(model, d, method, sigma=0.1, rounds=2, seed=cfg.SEED):
    if method == "tf":
        return solve(model, d, [{}])
    if method == "tf_noise":
        gen = torch.Generator(device=d["yn"].device)
        gen.manual_seed(seed)
        return solve(model, d, [dict(sigma=sigma, gen=gen)])
    if method == "closed_loop":
        solve(model, d, [{}])
        T = d["yn"].shape[1]
        for _ in range(rounds):
            solve(model, d, [{}] + [dict(n_obs=int(round(f * T))) for f in PREFIX_FRACS])
        return model
    raise ValueError(method)


# ------------------------------------------------------------------ inversion (every step observed)
def prefix_loss(model, lab, xyn, static_n, y, n):
    """Mean one-step error over the first n steps, feedback = real latent. Differentiable in xyn. [R]"""
    c = model.context(lab, static_n, xyn)
    base = c @ model.Win + model.bias
    const, qr = model._readout_parts(c)
    r, prev = c.new_zeros(len(c), model.n), c.new_zeros(len(c), y.shape[-1])
    sq = c.new_zeros(len(c))
    for t in range(n):
        r = model._step(base, r, prev)
        sq = sq + (const + r @ qr - y[:, t]).square().mean(1)
        prev = y[:, t]
    return sq / n


def infer(model, d, space, n, iters=80, lr=0.05, polish=15):
    """-> label_hat [B] (np), goal_m [B, 2] (np), loss per label [B, 2] (np)."""
    x0 = C.starts(space, d)  # [B, 2, S, 2]
    B, _, S, _ = x0.shape
    lab, static, y = C.grad_rows(d, x0)
    y = y[:, :n]
    x = x0.reshape(-1, 2).clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        prefix_loss(model, lab, x, static, y, n).sum().backward()
        opt.step()
        with torch.no_grad():
            x.copy_(C.clamp_box(space, x))
    with torch.no_grad():
        L = prefix_loss(model, lab, x, static, y, n).view(B, 2, S)
    _, _, per_label = C.pick(L, x.detach().view(B, 2, S, 2))  # best goal per label [B, 2, 2]
    # L-BFGS polish of the best goal of each label
    lab2 = torch.arange(2, device=x.device).repeat(B)
    b2 = torch.arange(B, device=x.device).repeat_interleave(2)
    xp = per_label.reshape(-1, 2).clone().requires_grad_(True)
    if polish:
        opt = torch.optim.LBFGS([xp], lr=1, max_iter=polish, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = prefix_loss(model, lab2, xp, d["static_n"][b2], d["yn"][b2, :n], n).sum()
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        xp.copy_(C.clamp_box(space, xp))
        L2 = prefix_loss(model, lab2, xp, d["static_n"][b2], d["yn"][b2, :n], n).view(B, 2)
    lab_hat = L2.argmin(1)
    goal_n = xp.detach().view(B, 2, 2)[torch.arange(B, device=x.device), lab_hat]
    return lab_hat.cpu().numpy(), space.to_m(goal_n), L2.cpu().numpy()


@torch.no_grad()
def forecast(model, d, label, xyn, n):
    """Observe every step of the first n, then autonomous. [B, T, 128] normalised."""
    c = model.context(torch.as_tensor(label, device=d["yn"].device), d["static_n"], xyn)
    return model.predict(c, d["yn"].shape[1], d["yn"][:, :n], 1)
