"""Experiments of the continuous-action visuomotor CESN (run with CESN_DATASET=continuous).

    python -m CLEAVER_OPTIMIZED.continuous.experiments select
    python -m CLEAVER_OPTIMIZED.continuous.experiments optimizers
    python -m CLEAVER_OPTIMIZED.continuous.experiments main
    python -m CLEAVER_OPTIMIZED.continuous.experiments baseline

select      reservoir size / leak / ridge on validation (forward model quality with the TRUE context: autonomous
            rollout and forecast after the operating prefix; no inversion involved, so no method is favoured)
optimizers  inversion methods and iteration budgets on validation at the operating prefix (both modalities);
            the iteration budget of inverse_lbfgs is the smallest within tolerance of its best (selected.json)
main        CESN: inversion of theta = [s, reach, goal] from every prefix and observed-modality set on validation,
            test (held-out positions), novel (unseen action values) and off-grid; forecast with the inferred context
            vs the true context and the training-mean context; PAIN = s_hat > tau (tau from the training contacts)
baseline    GRU / LSTM with the same interface, same inversion (inverse map + L-BFGS) and the same metrics
All results: per-episode CSV + summary JSON in data.OUT.
"""
import argparse
import copy
import csv
import json
import time
from collections import defaultdict

import numpy as np
import torch

from CLEAVER_OPTIMIZED.continuous import data as D
from CLEAVER_OPTIMIZED.continuous import inversion as I
from CLEAVER_OPTIMIZED.continuous.model import CESN, RNN, theta_context
from CLEAVER_OPTIMIZED.visuomotor.data import NZ

SEEDS = (42, 1, 2, 3, 4)
NS = (3, 5, 10, 15, 20, 30)  # observed steps (6 ... 60 % of the 50-step episode)
N_OP = 10                    # operating point: 20 % of the episode, before any edge contact (earliest contact step 17)
MOD_SETS = {"vision": ("z",), "joints": ("q",), "vision+joints": ("z", "q")}
EVAL_SETS = ("validation", "test", "novel", "offgrid")
SEARCH = dict(n=(1000, 1500, 2000, 3000), leak=(0.03, 0.06, 0.12), ridge=(10.0, 100.0, 1000.0, 10000.0))  # first pass (leak .06-.25, ridge 1-100) had its optimum on the edge
SIZE_TOL = 0.05  # cost-aware rule: the smallest reservoir whose validation score is within 5 % of the best
FIXED = dict(training="md_closed_loop", rounds=1, gain_q=3.0)
OPT_CONFIGS = ([("inverse", 0)] + [("inverse_lbfgs", k) for k in (3, 5, 10, 20)]
               + [("center_lbfgs", k) for k in (5, 10, 20)] + [("multistart", k) for k in (5, 10, 20)]
               + [("grid", 0)])
TOL_MM, TOL_S = 1.0, 0.02
RNN_HP = dict(gru=dict(hidden=256, lr=3e-3), lstm=dict(hidden=256, lr=3e-3))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def summarise(rows, by, metrics):
    """Mean of metrics over rows grouped by the fields in `by` (plus the number of rows)."""
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in by)].append(r)
    out = []
    for k, rr in g.items():
        row = dict(zip(by, k))
        for m in metrics:
            v = [float(r[m]) for r in rr if r.get(m) not in (None, "")]
            row[m] = float(np.mean(v)) if v else None
        row["count"] = len(rr)
        out.append(row)
    return out


# ------------------------------------------------------------------ models
def selected():
    p = D.OUT / "select" / "selected.json"
    return json.loads(p.read_text())["selected"] if p.exists() else dict(n=3000, leak=0.12, ridge=10.0)


def build(sets, seed, dev, hp=None, inverse=True):
    hp = hp or selected()
    m = CESN(dev, seed=seed, n=hp["n"], leak=hp["leak"], gain_q=FIXED["gain_q"])
    m.fit(sets["train"], ridge=hp["ridge"], training=FIXED["training"], rounds=FIXED["rounds"])
    if inverse:
        I.fit_inverse(m, sets["train"], sets["validation"])
    return m


def rnn_hp(kind):
    """GRU/LSTM hyper-parameters: tuned on this dataset (tune_rnn) if available, else the defaults."""
    p = D.OUT / "tune_rnn" / "selected.json"
    return json.loads(p.read_text())[kind] if p.exists() else RNN_HP[kind]


def build_rnn(kind, sets, seed, dev, hp=None):
    hp = hp or rnn_hp(kind)
    m = RNN(kind, dev, seed, hidden=hp["hidden"], lr=hp["lr"])
    stats = m.fit(sets["train"], sets["validation"], log=lambda s: log(s))
    I.fit_inverse(m, sets["train"], sets["validation"])
    return m, stats


# ------------------------------------------------------------------ metrics
@torch.no_grad()
def rollout(model, ep, theta_n, mods, n):
    obs = I.obs_of(ep, mods)
    return model.run(theta_context(theta_n, ep["static_n"]), D.T, obs, n=n)


def forecast_errors(pred, ep, info, n):
    """Per-episode errors on the unobserved future t >= n: latent RMSE (normalised) and arm-joint error (deg)."""
    z = (pred[:, n:, :NZ] - ep["zn"][:, n:]).square().mean((1, 2)).sqrt()
    q = D.q_physical(pred[:, n:, NZ:], info)
    qt = torch.as_tensor(ep["q"][:, n:], device=q.device)
    deg = torch.rad2deg((q[..., :7] - qt[..., :7]).abs()).mean((1, 2))
    grip = 1000 * (q[..., 7:9].sum(-1) - qt[..., 7:9].sum(-1)).abs().mean(1)
    return z.cpu().numpy(), deg.cpu().numpy(), grip.cpu().numpy()


def theta_errors(theta_n, ep, box, tau):
    m = box.physical(theta_n)
    s_hat, r_hat, g_hat = m[:, 0], m[:, 1], m[:, 2:]
    return dict(s_hat=s_hat, s_err=np.abs(s_hat - ep["s"]), reach_err=np.abs(r_hat - ep["reach"]),
                goal_mm=1000 * np.linalg.norm(g_hat - ep["xy"], axis=1),
                pain_hat=(s_hat > tau).astype(int), pain_ok=((s_hat > tau).astype(int) == ep["pain"]).astype(int))


def episode_rows(ep, base, n, th, fc=None):
    out = []
    for i, key in enumerate(ep["keys"]):
        r = dict(base, n=n, key=key, object_id=int(ep["object_id"][i]), action_set=ep["action_set"][i],
                 s=float(ep["s"][i]), reach=float(ep["reach"][i]), pain=int(ep["pain"][i]),
                 contact_step=int(ep["contact"][i]))
        r.update({k: float(v[i]) for k, v in th.items()})
        if fc:
            r.update({k: float(v[i]) for k, v in fc.items()})
        out.append(r)
    return out


# ------------------------------------------------------------------ select
def cmd_select(sets, info, box, dev, a):
    out = D.OUT / "select"
    out.mkdir(parents=True, exist_ok=True)
    va = sets["validation"]
    rows = []
    for n in SEARCH["n"]:
        for leak in SEARCH["leak"]:
            for ridge in SEARCH["ridge"]:
                hp = dict(n=n, leak=leak, ridge=ridge)
                for seed in SEEDS[:3]:
                    t0 = time.perf_counter()
                    m = build(sets, seed, dev, hp, inverse=False)
                    with torch.no_grad():
                        Y = torch.cat([va["zn"], va["qn"]], -1)
                        auto = float((rollout(m, va, va["theta_n"], (), 0) - Y).square().mean())
                        fc = float((rollout(m, va, va["theta_n"], ("z", "q"), N_OP) - Y)[:, N_OP:].square().mean())
                    rows.append(dict(hp, seed=seed, autonomous_mse=auto, forecast_mse=fc,
                                     score=(auto + fc) / 2, fit_seconds=time.perf_counter() - t0))
                    log("select", hp, seed, f"auto {auto:.4f} forecast {fc:.4f}")
                    del m
                    torch.cuda.empty_cache()
    write_csv(out / "select.csv", rows)
    summ = summarise(rows, ("n", "leak", "ridge"), ("autonomous_mse", "forecast_mse", "score", "fit_seconds"))
    top = min(r["score"] for r in summ)
    ok = [r for r in summ if r["score"] <= (1 + SIZE_TOL) * top]
    best = min(ok, key=lambda r: (r["n"], r["score"]))
    sel = dict(n=int(best["n"]), leak=float(best["leak"]), ridge=float(best["ridge"]))
    write_json(out / "selected.json", dict(selected=sel, criterion="validation mean of autonomous and N_OP-forecast "
                                           "MSE, true context, seeds 42/1/2; smallest reservoir within "
                                           f"{SIZE_TOL:.0%} of the best score (inversion cost grows with N)",
                                           best_score=top, fixed=FIXED, summary=summ))
    log("SELECTED", sel)


# ------------------------------------------------------------------ optimizers
def cmd_optimizers(sets, info, box, dev, a):
    out = D.OUT / "optimizers"
    out.mkdir(parents=True, exist_ok=True)
    va = sets["validation"]
    tau = info["pain_tau"]
    rows = []
    for seed in SEEDS:
        m = build(sets, seed, dev)
        for method, k in OPT_CONFIGS:
            if method == "grid" and seed not in SEEDS[:a.grid_seeds]:
                continue
            res = I.invert(m, va, box, (N_OP,), ("z", "q"), method=method, iters=k)
            th = theta_errors(res["est"][N_OP], va, box, tau)
            base = dict(seed=seed, method=method, iters=k, seconds_per_episode=res["seconds"] / len(va["keys"]),
                        evaluations=res["evaluations"], updates=res["updates"])
            rows += episode_rows(va, base, N_OP, th)
            log("opt", seed, method, k, f"goal {th['goal_mm'].mean():.1f} mm  s {th['s_err'].mean():.3f}  "
                f"reach {th['reach_err'].mean():.1f}  {1000 * base['seconds_per_episode']:.2f} ms/ep")
        del m
        torch.cuda.empty_cache()
    write_csv(out / "optimizers.csv", rows)
    summ = summarise(rows, ("method", "iters"), ("goal_mm", "s_err", "reach_err", "pain_ok", "seconds_per_episode",
                                                  "evaluations", "updates"))
    inv = [r for r in summ if r["method"] == "inverse_lbfgs"]
    bg, bs = min(r["goal_mm"] for r in inv), min(r["s_err"] for r in inv)
    ok = [r for r in inv if r["goal_mm"] <= bg + TOL_MM and r["s_err"] <= bs + TOL_S]
    iters = int(min(ok, key=lambda r: r["iters"])["iters"])
    write_json(out / "selected.json", dict(iters=iters, rule=f"fewest inverse_lbfgs iterations within {TOL_MM} mm "
                                           f"goal and {TOL_S} s error of the best budget (validation, n={N_OP})",
                                           summary=summ))
    log("SELECTED iters", iters)


def main_iters():
    p = D.OUT / "optimizers" / "selected.json"
    return json.loads(p.read_text())["iters"] if p.exists() else 10


# ------------------------------------------------------------------ main / baseline
def evaluate(m, name, sets, info, box, seed, methods, mods_sets, ns, extra=None):
    tau = info["pain_tau"]
    rows = []
    mean_theta = sets["train"]["theta_n"].mean(0)
    for sname in EVAL_SETS:
        ep = sets[sname]
        for mlabel in mods_sets:
            mods = MOD_SETS[mlabel]
            for method, k in methods:
                res = I.invert(m, ep, box, ns, mods, method=method, iters=k)
                for n in ns:
                    th = theta_errors(res["est"][n], ep, box, tau)
                    fc = {}
                    for ctx, theta in (("inferred", res["est"][n]), ("true", ep["theta_n"]),
                                       ("mean", mean_theta.expand(len(ep["keys"]), 4))):
                        z, deg, grip = forecast_errors(rollout(m, ep, theta, mods, n), ep, info, n)
                        fc.update({f"z_rmse_{ctx}": z, f"joint_deg_{ctx}": deg, f"grip_mm_{ctx}": grip})
                    base = dict(model=name, seed=seed, set=sname, mods=mlabel, method=method, iters=k,
                                seconds_per_episode=res["seconds"] / len(ep["keys"]), **(extra or {}))
                    rows += episode_rows(ep, base, n, th, fc)
                g = theta_errors(res["est"][N_OP], ep, box, tau) if N_OP in ns else None
                if g:
                    log(name, seed, sname, mlabel, method, f"n{N_OP}: goal {g['goal_mm'].mean():.1f} mm "
                        f"s {g['s_err'].mean():.3f} reach {g['reach_err'].mean():.1f} pain {g['pain_ok'].mean():.3f}")
    return rows


METRICS = ("goal_mm", "s_err", "reach_err", "pain_ok", "z_rmse_inferred", "z_rmse_true", "z_rmse_mean",
           "joint_deg_inferred", "joint_deg_true", "joint_deg_mean", "grip_mm_inferred", "grip_mm_true",
           "grip_mm_mean", "seconds_per_episode")


def hp_override(a):
    """--n: reservoir-size sensitivity (other hyper-parameters as selected; NOT a re-selection on test)."""
    hp = dict(selected())
    if a.n:
        hp["n"] = a.n
    return hp, (f"_n{a.n}" if a.n else "")


def cmd_main(sets, info, box, dev, a):
    hp, tag = hp_override(a)
    out = D.OUT / ("main" + tag)
    out.mkdir(parents=True, exist_ok=True)
    k = main_iters()
    rows = []
    for seed in SEEDS:
        m = build(sets, seed, dev, hp)
        methods = [("inverse", 0), ("inverse_lbfgs", k), ("multistart", k)]
        rows += evaluate(m, "cesn", sets, info, box, seed, methods, MOD_SETS, NS,
                         extra=dict(inverse_ridge_vj=m.inverse[("z", "q")]["ridge"]))
        if seed in SEEDS[:a.grid_seeds]:
            rows += evaluate(m, "cesn", sets, info, box, seed, [("grid", 0)], ("vision+joints",), (N_OP,))
        write_csv(out / "episodes.csv", rows)
        del m
        torch.cuda.empty_cache()
    summ = summarise(rows, ("model", "set", "mods", "method", "n"), METRICS)
    summ_act = summarise(rows, ("model", "set", "action_set", "mods", "method", "n"), METRICS)
    write_json(out / "summary.json", dict(info=info, hp=hp, iters=k, ns=NS, n_op=N_OP, summary=summ,
                                          by_action_set=summ_act))
    log("DONE main")


def cmd_baseline(sets, info, box, dev, a):
    out = D.OUT / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    k = main_iters()
    rows, train = [], []
    for seed in SEEDS:
        for kind in a.kinds:
            m, stats = build_rnn(kind, sets, seed, dev)
            train.append(dict(kind=kind, seed=seed, **stats, parameters=m.trainable_parameters()))
            rows += evaluate(m, kind, sets, info, box, seed, [("inverse", 0), ("inverse_lbfgs", k)],
                             ("vision+joints",), NS)
            write_csv(out / "episodes.csv", rows)
            del m
            torch.cuda.empty_cache()
    summ = summarise(rows, ("model", "set", "mods", "method", "n"), METRICS)
    write_json(out / "summary.json", dict(iters=k, training=train, hp={kd: rnn_hp(kd) for kd in a.kinds},
                                          summary=summ))
    log("DONE baseline")


# ------------------------------------------------------------------ crossmodal
CROSS_NS = (10, 20, 30, D.T)  # D.T: the whole episode observed in one modality


@torch.no_grad()
def missing_errors(pred, ep, info, missing, t0, t1):
    """Error of the UNOBSERVED modality on steps t0 <= t < t1, per episode."""
    if missing == "z":
        return (pred[:, t0:t1, :NZ] - ep["zn"][:, t0:t1]).square().mean((1, 2)).sqrt().cpu().numpy()
    q = D.q_physical(pred[:, t0:t1, NZ:], info)
    qt = torch.as_tensor(ep["q"][:, t0:t1], device=q.device)
    return torch.rad2deg((q[..., :7] - qt[..., :7]).abs()).mean((1, 2)).cpu().numpy()


def crossmodal_rows(m, name, sets, info, box, seed, k):
    """Observe ONE modality for n steps, infer theta from it (inverse map + L-BFGS), generate the other modality.
    Missing-modality error during the observed window (cross-modal reconstruction) and over the whole episode,
    with the inferred and with the true context."""
    tau = info["pain_tau"]
    rows = []
    for sname in ("test", "novel", "offgrid"):
        ep = sets[sname]
        for obs_m, missing in (("z", "q"), ("q", "z")):
            res = I.invert(m, ep, box, CROSS_NS, (obs_m,), method="inverse_lbfgs", iters=k)
            for n in CROSS_NS:
                th = theta_errors(res["est"][n], ep, box, tau)
                fc = {}
                for ctx, theta in (("inferred", res["est"][n]), ("true", ep["theta_n"])):
                    pred = rollout(m, ep, theta, (obs_m,), n)
                    fc[f"missing_window_{ctx}"] = missing_errors(pred, ep, info, missing, 0, n)
                    fc[f"missing_all_{ctx}"] = missing_errors(pred, ep, info, missing, 0, D.T)
                base = dict(model=name, seed=seed, set=sname, observed="vision" if obs_m == "z" else "joints",
                            missing_unit="latent_rmse" if missing == "z" else "joint_deg")
                rows += episode_rows(ep, base, n, th, fc)
            log(name, seed, sname, "observed", obs_m, f"n{D.T}: missing window "
                f"{np.mean(fc['missing_window_inferred']):.3f} (true ctx {np.mean(fc['missing_window_true']):.3f})")
    return rows


CROSS_METRICS = ("goal_mm", "s_err", "reach_err", "pain_ok", "missing_window_inferred", "missing_window_true",
                 "missing_all_inferred", "missing_all_true")


def cmd_crossmodal(sets, info, box, dev, a):
    out = D.OUT / "crossmodal"
    out.mkdir(parents=True, exist_ok=True)
    k = main_iters()
    rows = []
    for seed in SEEDS:
        m = build(sets, seed, dev)
        rows += crossmodal_rows(m, "cesn", sets, info, box, seed, k)
        del m
        for kind in a.kinds:
            m, _ = build_rnn(kind, sets, seed, dev)
            rows += crossmodal_rows(m, kind, sets, info, box, seed, k)
            del m
        torch.cuda.empty_cache()
        write_csv(out / "episodes.csv", rows)
    summ = summarise(rows, ("model", "set", "observed", "n"), CROSS_METRICS)
    write_json(out / "summary.json", dict(iters=k, ns=CROSS_NS, summary=summ))
    log("DONE crossmodal")


# ------------------------------------------------------------------ RNN tuning
RNN_SEARCH = dict(hidden=(128, 256, 512), lr=(1e-3, 3e-3))


def cmd_tune_rnn(sets, info, box, dev, a):
    """GRU/LSTM hyper-parameters on validation with the SAME criterion as the CESN selection (mean of autonomous
    and N_OP-forecast MSE with the true context), 3 seeds. Writes tune_rnn/selected.json (used by build_rnn)."""
    out = D.OUT / "tune_rnn"
    out.mkdir(parents=True, exist_ok=True)
    va = sets["validation"]
    Y = torch.cat([va["zn"], va["qn"]], -1)
    rows = []
    for kind in a.kinds:
        for hidden in RNN_SEARCH["hidden"]:
            for lr in RNN_SEARCH["lr"]:
                for seed in SEEDS[:3]:
                    t0 = time.perf_counter()
                    m = RNN(kind, dev, seed, hidden=hidden, lr=lr)
                    stats = m.fit(sets["train"], va, log=lambda s: None)
                    with torch.no_grad():
                        auto = float((rollout(m, va, va["theta_n"], (), 0) - Y).square().mean())
                        fc = float((rollout(m, va, va["theta_n"], ("z", "q"), N_OP) - Y)[:, N_OP:].square().mean())
                    rows.append(dict(kind=kind, hidden=hidden, lr=lr, seed=seed, autonomous_mse=auto, forecast_mse=fc,
                                     score=(auto + fc) / 2, epochs=stats["epochs"],
                                     fit_seconds=time.perf_counter() - t0, parameters=m.trainable_parameters()))
                    log("tune", kind, hidden, lr, seed, f"auto {auto:.4f} forecast {fc:.4f} ({stats['epochs']} ep)")
                    del m
                    torch.cuda.empty_cache()
                write_csv(out / "tune.csv", rows)
    summ = summarise(rows, ("kind", "hidden", "lr"), ("autonomous_mse", "forecast_mse", "score", "fit_seconds",
                                                      "parameters"))
    sel = {}
    for kind in a.kinds:
        best = min((r for r in summ if r["kind"] == kind), key=lambda r: r["score"])
        sel[kind] = dict(hidden=int(best["hidden"]), lr=float(best["lr"]), score=best["score"])
    write_json(out / "selected.json", sel)
    write_json(out / "summary.json", dict(selected=sel, search=RNN_SEARCH, summary=summ))
    log("SELECTED", sel)


# ------------------------------------------------------------------ speed ablation
def cmd_speed(sets, info, box, dev, a):
    """Is it necessary to infer the reach duration (speed)? Inversion with reach inferred (4-D), held at the training
    mean (as a model that ignores speed) or given the true value (oracle). 5 seeds, both modalities."""
    out = D.OUT / "speed"
    out.mkdir(parents=True, exist_ok=True)
    k = main_iters()
    tau = info["pain_tau"]
    rows = []
    for seed in SEEDS:
        m = build(sets, seed, dev)
        for sname in ("validation", "test", "novel", "offgrid"):
            ep = sets[sname]
            for mode, fix in (("inferred", None), ("mean", {1: 0.0}), ("true", {1: ep["theta_n"][:, 1]})):
                res = I.invert(m, ep, box, NS, ("z", "q"), method="inverse_lbfgs", iters=k, fix=fix)
                for n in NS:
                    th = theta_errors(res["est"][n], ep, box, tau)
                    z, deg, grip = forecast_errors(rollout(m, ep, res["est"][n], ("z", "q"), n), ep, info, n)
                    rows += episode_rows(ep, dict(seed=seed, set=sname, speed=mode), n, th,
                                         dict(z_rmse=z, joint_deg=deg, grip_mm=grip))
                log("speed", seed, sname, mode, f"n{N_OP}: s {np.mean([r['s_err'] for r in rows[-len(ep['keys']) * len(NS):] if r['n'] == N_OP]):.3f}")
        del m
        torch.cuda.empty_cache()
        write_csv(out / "episodes.csv", rows)
    summ = summarise(rows, ("set", "speed", "n"), ("s_err", "goal_mm", "reach_err", "pain_ok", "z_rmse", "joint_deg"))
    write_json(out / "summary.json", dict(iters=k, ns=NS, summary=summ))
    log("DONE speed")


# ------------------------------------------------------------------ efficiency
def _single_episode_ms(m, ep, box, k, dev, reps=20):
    """Median wall time (ms) of the online inversion (inverse map + L-BFGS, n = N_OP, both modalities) of ONE
    episode, over the first `reps` test episodes; after a warm-up."""
    one = lambda i: D.subset(ep, [i])
    I.invert(m, one(0), box, (N_OP,), ("z", "q"), method="inverse_lbfgs", iters=k)
    ts, est = [], []
    for i in range(reps):
        r = I.invert(m, one(i), box, (N_OP,), ("z", "q"), method="inverse_lbfgs", iters=k)
        ts.append(r["seconds"])
        est.append(r["est"][N_OP])
    return 1000 * float(np.median(ts)), torch.cat(est)


def _to(sets, box, dev):
    out = {}
    for name in ("train", "validation", "test"):
        out[name] = {kk: (v.to(dev) if torch.is_tensor(v) else v) for kk, v in sets[name].items()}
    b = D.Box(box.lo_m[2:], box.hi_m[2:], dev)
    return out, b


def cmd_efficiency(sets, info, box, dev, a):
    """Training cost and ONLINE inversion cost (one episode at a time) on GPU and CPU: CESN dense / sparse
    recurrent product, GRU, LSTM. Seeds 42/1/2. The sparse CESN must give the same estimates as the dense one."""
    out = D.OUT / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    k = main_iters()
    hp = selected()
    rows = []
    torch.set_num_threads(a.threads)
    for seed in SEEDS[:3]:
        t0 = time.perf_counter()
        m = build(sets, seed, dev, hp, inverse=False)
        torch.cuda.synchronize()
        fit = time.perf_counter() - t0
        I.fit_inverse(m, sets["train"], sets["validation"])
        models = [("cesn", m, dict(train_seconds=fit, parameters=m.trainable_parameters(), n=hp["n"]))]
        for kind in a.kinds:
            r, stats = build_rnn(kind, sets, seed, dev)
            models.append((kind, r, dict(stats, parameters=r.trainable_parameters())))
        for name, model, meta in models:
            for devname in ("cuda", "cpu"):
                d2 = torch.device(devname)
                s2, b2 = _to(sets, box, d2)
                if name == "cesn":
                    mm = CESN(d2, seed=seed, n=hp["n"], leak=hp["leak"], gain_q=FIXED["gain_q"])
                    mm.readout = model.readout.to(d2)
                    mm.inverse = {kk: dict(v, W=v["W"].to(d2)) for kk, v in model.inverse.items()}
                    variants = (("cesn_dense", False), ("cesn_sparse", True))
                else:
                    mm = copy.deepcopy(model).to(d2)
                    mm.dev = d2
                    mm.inverse = {kk: dict(v, W=v["W"].to(d2)) for kk, v in model.inverse.items()}
                    variants = ((name, None),)
                ref = None
                for label, sp in variants:
                    if sp is not None:
                        mm.set_sparse(sp)
                    ms, est = _single_episode_ms(mm, s2["test"], b2, k, d2)
                    diff = None if ref is None else float((est - ref).abs().max())
                    ref = est if ref is None else ref
                    rows.append(dict(model=label, seed=seed, device=devname, threads=a.threads, n_obs=N_OP, iters=k,
                                     online_inversion_ms=ms, max_diff_vs_dense=diff, **meta))
                    log("eff", seed, label, devname, f"{ms:.1f} ms/episode", "" if diff is None else f"diff {diff:.1e}")
        write_csv(out / "efficiency.csv", rows)
        torch.cuda.empty_cache()
    summ = summarise(rows, ("model", "device"), ("online_inversion_ms", "train_seconds", "parameters",
                                                 "max_diff_vs_dense"))
    write_json(out / "summary.json", dict(hp=hp, iters=k, threads=a.threads, summary=summ))
    log("DONE efficiency")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("select", "optimizers", "main", "baseline", "crossmodal",
                                            "efficiency", "tune_rnn", "speed"))
    ap.add_argument("--threads", type=int, default=8, help="efficiency: CPU threads")
    ap.add_argument("--n", type=int, default=0, help="main: reservoir size override (sensitivity)")
    ap.add_argument("--grid-seeds", type=int, default=1, help="seeds that also run the (expensive) grid")
    ap.add_argument("--kinds", nargs="+", default=["gru", "lstm"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    sets, info, box = D.load(dev)
    D.OUT.mkdir(parents=True, exist_ok=True)
    write_json(D.OUT / "info.json", info)
    log("sets", info["sizes"], "T", D.T, "tau", info["pain_tau"])
    dict(select=cmd_select, optimizers=cmd_optimizers, main=cmd_main, baseline=cmd_baseline,
         crossmodal=cmd_crossmodal, efficiency=cmd_efficiency, tune_rnn=cmd_tune_rnn,
         speed=cmd_speed)[a.command](
        sets, info, box, dev, a)


if __name__ == "__main__":
    main()
