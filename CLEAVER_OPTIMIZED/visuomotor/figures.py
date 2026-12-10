"""Paper figures of the visuomotor CESN (from the result CSVs; the example figure also runs the model).

    python -m CLEAVER_OPTIMIZED.visuomotor.figures            all figures -> outputs/final/visuomotor_<AE>/figures/

  forecast_vs_observed   MAIN: forecast error of the generated part vs share of the episode observed (vision +
                         joints observed, context inferred), against the references and the GRU / LSTM baselines;
                         joints (deg) and image MSE, test and off-grid; mean +- sd over seeds
  forecast_example       one representative test episode per outcome (median joint error at 30 % observed, not
                         chosen by hand): real vs generated frames and joint / gripper curves
  inversion              goal error vs share observed for grid / L-BFGS / Adam, and seconds per episode
  crossmodal             vision -> joints and joints -> vision, inferred context, prefix (30 %) vs stream
"""
import csv
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.visuomotor import data as V
from CLEAVER_OPTIMIZED.visuomotor import experiments as E
from CLEAVER_OPTIMIZED.visuomotor.experiments import OUT

# categorical slots in fixed order (reference palette, slots 1-6), one per entity
COL = {"cesn_inferred": "#257de0", "outcome_mean": "#f47230", "most_similar_scene": "#00b894",
       "freeze_last": "#f2a600", "gru": "#ee7fac", "lstm": "#008a17"}
LABEL = {"cesn_inferred": "CESN, inferred context", "cesn_true_context": "CESN, true context (reference)",
         "outcome_mean": "outcome mean", "most_similar_scene": "most similar training scene",
         "freeze_last": "freeze last observation", "gru": "GRU, inferred context", "lstm": "LSTM, inferred context"}
SET_NAME = {"validation": "validation", "test": "test (held-out grid)", "offgrid": "off-grid (unseen goals)"}
TEXT, GRID = "#191919", "#e6e6e6"
FIG = OUT / "figures"

plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.5, "legend.fontsize": 5.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.3, "savefig.dpi": 400, "savefig.bbox": "tight"})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def stats(rows, key, **match):
    """{n: (mean, sd)} over seeds of rows matching all fields."""
    d = collections.defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in match.items()) and r.get(key, "") != "":
            d[int(float(r["n"]))].append(float(r[key]))
    return {n: (np.mean(v), np.std(v)) for n, v in sorted(d.items())}


def pct(n):
    return 100 * n / V.T


def line(ax, st, color, label, dashed=False, bars=False, dx=0.0, markers=True):
    """Mean over seeds; spread as a shaded band, or (bars=True) as error bars with horizontal caps, shifted by dx
    (in % of the episode) so that the bars of different methods do not overlap."""
    x = np.array([pct(n) for n in st]) + dx
    m = np.array([v[0] for v in st.values()])
    s = np.array([v[1] for v in st.values()])
    kw = dict(marker="o", ms=2.6, markeredgecolor="white", markeredgewidth=0.5) if markers else dict(marker=None)
    ax.plot(x, m, color=color, ls="--" if dashed else "-", label=label, lw=1.0 if dashed else 1.3, **kw)
    if bars is None:
        return
    if bars:
        ax.errorbar(x, m, yerr=s, fmt="none", ecolor=color, elinewidth=0.7, capsize=1.6, capthick=0.7)
    else:
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)


def forecast_vs_observed():
    rows = read(OUT / "forecast" / "rows.csv")
    bdir = next((OUT / f for f in ("baseline_tuned", "baseline") if (OUT / f / "rows.csv").exists()), None)
    base = read(bdir / "rows.csv") if bdir else []
    metrics = (("joint_deg", "arm joints (deg)"), ("image_mse_e3", "image MSE (x1e-3)"))
    sets = ("test", "offgrid")
    fig, axes = plt.subplots(len(metrics), len(sets), figsize=(3.5, 3.4), sharex=True)
    for j, s in enumerate(sets):
        for i, (key, ylab) in enumerate(metrics):
            ax = axes[i, j]
            order = ("outcome_mean", "gru", "lstm", "cesn_inferred")
            off = dict(zip(order, np.linspace(-1.2, 1.2, len(order))))
            for method in ("outcome_mean",):
                line(ax, stats(rows, key, set=s, observed="vision+joints", method=method), COL[method], LABEL[method],
                     bars=True, dx=off[method])
            for kind in ("gru", "lstm"):
                st = stats(base, key, kind=kind, set=s, observed="vision+joints", context="inferred")
                if st:
                    line(ax, st, COL[kind], LABEL[kind], bars=True, dx=off[kind])
            line(ax, stats(rows, key, set=s, observed="vision+joints", method="cesn_true_context"),
                 "#191919", LABEL["cesn_true_context"], dashed=True, markers=False, bars=None)
            line(ax, stats(rows, key, set=s, observed="vision+joints", method="cesn_inferred"),
                 COL["cesn_inferred"], LABEL["cesn_inferred"], bars=True, dx=off["cesn_inferred"])
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title({"test": "test", "offgrid": "off-grid"}[s], color=TEXT)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == len(metrics) - 1:
                ax.set_xlabel("episode observed (%)")
    for ax in axes.flat:
        ax.set_xticks([pct(n) for n in E.FORECAST_NS], ["10", "20", "30", "50"])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0,
               handlelength=1.8)
    save(fig, "forecast_vs_observed")


def inversion():
    """(a) goal error of the main inversion (inverse map + joint L-BFGS) vs share observed, test and off-grid
    (5 seeds), exhaustive grid as grey reference markers; (b) time per episode at 20 % observed (validation, mean
    over seeds): grid, 18-run L-BFGS (2 labels x 3 x 3 starts), joint L-BFGS from the centre, inverse map + joint
    L-BFGS; goal error written on each bar."""
    rows = read(OUT / "inversion" / "rows.csv")
    opt = read(OUT / "optimizers" / "rows.csv")
    it = str(E.main_iters())
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    for st_, color, dx in (("test", "#257de0", -0.5), ("offgrid", "#0b3d7a", 0.5)):
        line(ax, stats(rows, "goal_err_mm", set=st_, observed="vision+joints", method=E.MAIN_INV), color,
             "test" if st_ == "test" else "off-grid", bars=True, dx=dx)
        g = stats(rows, "goal_err_mm", set=st_, observed="vision+joints", method="grid")
        ax.scatter([pct(n) + dx for n in g], [v[0] for v in g.values()], marker="x", s=10, lw=0.7, color="#7a7a7a",
                   zorder=4, label="grid (reference)" if st_ == "test" else None)
    ax.set_xlabel("episode observed (%)")
    ax.set_ylabel("goal error (mm)")
    ax.set_xticks([pct(n) for n in E.NS], ["5", "10", "20", "30", "50"])
    ax.set_ylim(bottom=0)
    ax.set_title("(a) goal error", color=TEXT)
    ax.legend(loc="upper right", handlelength=1.5)
    ax = axes[1]
    pick = collections.defaultdict(list)
    for r in opt:
        if r["observed"] == "vision+joints" and int(float(r["n"])) == E.N_OP:
            pick[(r["method"], str(int(float(r["iters"]))))].append(r)
    bars = (("grid", "0", "grid", "#999999"), ("lbfgs", "10", "18 starts\n(2x3x3)", "#84b9f3"),
            ("joint_center", "10", "1 start\n(centre)", "#00b894"), (E.MAIN_INV, it, "inverse\nmap + 1", "#257de0"))
    for k, (m, it_, name, color) in enumerate(bars):
        rr = pick[(m, it_)]
        sec = 1e3 * np.mean([float(r["seconds_per_episode"]) for r in rr])
        err = np.mean([float(r["goal_err_mm"]) for r in rr])
        ax.bar(k, sec, color=color, width=0.62)
        ax.text(k, sec, f"{err:.1f}\nmm", ha="center", va="bottom", fontsize=5, color=TEXT, linespacing=0.9)
    ax.set_xticks(range(len(bars)), [b[2] for b in bars], fontsize=5)
    ax.set_ylabel("ms per episode")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) cost at 20 % (val.)", color=TEXT)
    fig.tight_layout(w_pad=0.8)
    save(fig, "inversion")


def crossmodal():
    rows = read(OUT / "crossmodal" / "rows.csv")
    sets = ("validation", "test", "offgrid")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85))
    for ax, (src, key, ylab) in zip(axes, (("z", "joint_deg", "vision -> joints\narm joint error (deg)"),
                                           ("q", "image_mse_e3", "joints -> vision\nimage MSE (x1e-3)"))):
        for k, mode in enumerate(("prefix", "stream")):
            v = [[float(r[key]) for r in rows if r["set"] == s and r["observed"] == src and r["context"] == "inferred"
                  and r["mode"] == mode] for s in sets]
            x = np.arange(len(sets)) + (k - 0.5) * 0.36
            ax.bar(x, [np.mean(a) for a in v], width=0.34, yerr=[np.std(a) for a in v], capsize=1.5,
                   color="#257de0" if mode == "prefix" else "#84b9f3", edgecolor="white", linewidth=0.8,
                   error_kw=dict(ecolor="#666666", elinewidth=0.7, capthick=0.7),
                   label="observed 30 %, then generated" if mode == "prefix" else "observed the whole episode")
        ax.set_xticks(np.arange(len(sets)), ["val.", "test", "off-grid"])
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02))
    save(fig, "crossmodal")


def forecast_example(n=None):
    from CLEAVER_OPTIMIZED import data as D
    from CLEAVER_OPTIMIZED.autoencoder.compare import decode_seq
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    from CLEAVER_OPTIMIZED.goal_inversion import common as C
    from CLEAVER_OPTIMIZED.visuomotor import data as V
    from CLEAVER_OPTIMIZED.visuomotor import experiments as E
    from CLEAVER_OPTIMIZED.visuomotor import inversion as I
    import h5py
    n = n or E.N_OP
    dev = torch.device("cuda")
    sets, info, space = V.load(dev)
    m = E.build(cfg.SEED, dev, sets)
    ep, T = sets["test"], V.T
    lab, goal_m = E.invert(m, ep, space, (n,), ("z", "q"))["est"][n]
    with torch.no_grad():
        pred = m.run(E.ctx(m, ep, lab, space.to_n(goal_m).float()), T, E._obs_dict(ep, ("z", "q")), n=n)
    mean = E.outcome_mean(sets["train"], lab)
    qp, qm = V.q_physical(pred[..., E.NZ:], info).cpu().numpy(), V.q_physical(mean[..., E.NZ:], info).cpu().numpy()
    qt = ep["q"]
    err = np.rad2deg(np.abs(qp[:, n:, :7] - qt[:, n:, :7])).mean((1, 2))
    picks = []
    for k in (0, 1):
        idx = np.flatnonzero(ep["label"] == k)
        picks.append(idx[np.argsort(err[idx])[len(idx) // 2]])  # median episode of this outcome
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    times = example_times(n, T)
    fig = plt.figure(figsize=(7.5, 6.4))
    gs = fig.add_gridspec(4, len(times) + 2, height_ratios=[1, 1, 1, 1], hspace=0.45, wspace=0.08)
    outcome = ("safe", "pain")
    with h5py.File(V.SOURCES["test"], "r") as f:
        for row, j in enumerate(picks):
            rgb = V.raw_frames(f[ep["keys"][j]]["rgb"][()])
            ref = D.to_tensor(rgb[:1], "cuda")
            zst = torch.as_tensor(ep["static"][j], device=dev)[None]
            with torch.no_grad():
                dec = decode_seq(ae, ref, zst, pred[j, :, :E.NZ] * float(info["dynamic_scale"]) + zm).cpu().numpy()
            for c, t in enumerate(times):
                for r_, img, name in ((2 * row, rgb[t], "real"), (2 * row + 1, dec[t].transpose(1, 2, 0), "CESN")):
                    ax = fig.add_subplot(gs[r_, c])
                    ax.imshow(np.clip(img, 0, 255 if img.dtype == np.uint8 else 1))
                    ax.set_xticks([]), ax.set_yticks([])
                    ax.grid(False)
                    if r_ % 2 == 0:
                        ax.set_title(f"t = {t + 1}" + (" (last observed)" if t == n - 1 else ""), fontsize=7)
                    if c == 0:
                        ax.set_ylabel(f"{outcome[ep['label'][j]]}\n{name}", fontsize=7)
            ax = fig.add_subplot(gs[2 * row:2 * row + 2, len(times):])
            tt = np.arange(T)
            for d, cname in ((0, "#257de0"), (3, "#00b894")):
                ax.plot(tt, np.rad2deg(qt[j, :, d]), color="#191919", lw=1)
                ax.plot(tt[n:], np.rad2deg(qp[j, n:, d]), color=cname, lw=2)
                ax.plot(tt[n:], np.rad2deg(qm[j, n:, d]), color=cname, lw=1, ls=":")
                ax.text(4, np.rad2deg(qt[j, 0, d]), f"joint {d + 1}", fontsize=6, va="bottom", color=TEXT)
            ax.axvspan(0, n, color="#efefef", lw=0)
            ax.text(n / 2, ax.get_ylim()[0], "observed", ha="center", va="bottom", fontsize=6, color="#666666")
            if row == 1:
                ax.set_xlabel("step")
            ax.set_ylabel("angle (deg)")
            ax.yaxis.set_label_position("right")
            ax.yaxis.tick_right()
            if row == 0:
                from matplotlib.lines import Line2D
                ax.legend([Line2D([], [], color="#191919", lw=1), Line2D([], [], color="#666666", lw=2),
                           Line2D([], [], color="#666666", lw=1, ls=":")], ["real", "CESN", "outcome mean"],
                          loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=6, handlelength=1.5)
    fig.suptitle(f"Forecast after observing {round(100 * n / T)} % (vision + joints), context inferred; median test episode per "
                 "outcome (goal error " + " / ".join(f"{1000 * e:.0f}" for e in np.linalg.norm(goal_m[picks] - ep['xy'][picks], axis=1)) + " mm)",
                 color=TEXT, fontsize=8)
    save(fig, f"forecast_example_{round(100 * n / T)}pct")


def _example_data(n):
    """Shared by forecast_frames / forecast_joints: the forecast_example episodes (median joint error per outcome,
    not chosen by hand), their predictions, outcome means and decoded frames."""
    from CLEAVER_OPTIMIZED import data as D
    from CLEAVER_OPTIMIZED.autoencoder.compare import decode_seq
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    from CLEAVER_OPTIMIZED.goal_inversion import common as C
    from CLEAVER_OPTIMIZED.visuomotor import data as V
    from CLEAVER_OPTIMIZED.visuomotor import experiments as E
    from CLEAVER_OPTIMIZED.visuomotor import inversion as I
    import h5py
    n = n or E.N_OP
    dev = torch.device("cuda")
    sets, info, space = V.load(dev)
    m = E.build(cfg.SEED, dev, sets)
    ep, T = sets["test"], V.T
    lab, goal_m = E.invert(m, ep, space, (n,), ("z", "q"))["est"][n]
    with torch.no_grad():
        pred = m.run(E.ctx(m, ep, lab, space.to_n(goal_m).float()), T, E._obs_dict(ep, ("z", "q")), n=n)
    mean = E.outcome_mean(sets["train"], lab)
    qp, qm = V.q_physical(pred[..., E.NZ:], info).cpu().numpy(), V.q_physical(mean[..., E.NZ:], info).cpu().numpy()
    err = np.rad2deg(np.abs(qp[:, n:, :7] - ep["q"][:, n:, :7])).mean((1, 2))
    picks = []
    for k in (0, 1):
        idx = np.flatnonzero(ep["label"] == k)
        picks.append(idx[np.argsort(err[idx])[len(idx) // 2]])
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    real, gen = [], []
    with h5py.File(V.SOURCES["test"], "r") as f:
        for j in picks:
            rgb = V.raw_frames(f[ep["keys"][j]]["rgb"][()])
            ref = D.to_tensor(rgb[:1], "cuda")
            zst = torch.as_tensor(ep["static"][j], device=dev)[None]
            with torch.no_grad():
                dec = decode_seq(ae, ref, zst, pred[j, :, :E.NZ] * float(info["dynamic_scale"]) + zm).cpu().numpy()
            real.append(rgb)
            gen.append(np.clip(dec.transpose(0, 2, 3, 1), 0, 1))
    goal_err = 1000 * np.linalg.norm(goal_m[picks] - ep["xy"][picks], axis=1)
    return dict(picks=picks, label=ep["label"], q=ep["q"], qp=qp, qm=qm, real=real, gen=gen, goal_err=goal_err, T=T)


OUTCOME_COL = ("#257de0", "#f47230")  # SAFE, PAIN


def example_times(n, T):
    """Frames shown: last observed step, then generated steps spread to the end (full-rate steps / stride)."""
    k = V.STRIDE
    gen = {t for t in (n + 25 // k, 100 // k, 140 // k, 180 // k) if t > n + 10 // k}
    return tuple(sorted({n - 1} | gen | {T - 1}))[:6]


def forecast_frames(n=None):
    """Real vs generated frames of the example episodes (SAFE and PAIN), compact grid; no joint curves."""
    n = n or E.N_OP
    d = _example_data(n)
    T = d["T"]
    times = example_times(n, T)
    rows = [(r, kind) for r in range(2) for kind in ("real", "CESN")]
    fig, axes = plt.subplots(4, len(times), figsize=(7.2, 4.9), gridspec_kw=dict(hspace=0.06, wspace=0.03))
    for i, (r, kind) in enumerate(rows):
        j = d["picks"][r]
        for c, t in enumerate(times):
            ax = axes[i, c]
            ax.imshow(d["real"][r][t] if kind == "real" else d["gen"][r][t])
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(OUTCOME_COL[d["label"][j]] if kind == "CESN" else "#999999")
                sp.set_linewidth(1.5 if kind == "CESN" else 0.6)
            if i == 0:
                ax.set_title(f"t = {t + 1}" + ("\n(last observed)" if t == n - 1 else ""), fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{('SAFE', 'PAIN')[d['label'][j]]}\n{kind}", fontsize=7)
    save(fig, f"forecast_frames_{round(100 * n / T)}pct")


def forecast_joints(n=None):
    """3x3 grid, one panel per joint (7 arm joints in deg, 2 finger joints in mm): real, CESN forecast and outcome
    mean for the SAFE and the PAIN example episode."""
    from matplotlib.lines import Line2D
    n = n or E.N_OP
    d = _example_data(n)
    T = d["T"]
    tt = np.arange(T)
    fig, axes = plt.subplots(3, 3, figsize=(3.5, 3.3), sharex=True)
    for k, ax in enumerate(axes.flat):
        conv = (lambda v: np.rad2deg(v)) if k < 7 else (lambda v: 1000 * v)
        for r, j in enumerate(d["picks"]):
            col = OUTCOME_COL[d["label"][j]]
            ax.plot(tt, conv(d["q"][j, :, k]), color="#191919", lw=0.6)
            ax.plot(tt[n:], conv(d["qp"][j, n:, k]), color=col, lw=1.2)
            ax.plot(tt[n:], conv(d["qm"][j, n:, k]), color=col, lw=0.7, ls=":")
        ax.axvspan(0, n, color="#efefef", lw=0, zorder=0)
        ax.set_title((f"joint {k + 1}" if k < 7 else f"finger {k - 6}") + (" (deg)" if k < 7 else " (mm)"),
                     fontsize=6, color=TEXT, pad=2)
        ax.tick_params(labelsize=5, pad=1)
        if k >= 6:
            ax.set_xlabel("step", fontsize=6)
    handles = [Line2D([], [], color="#191919", lw=0.6), Line2D([], [], color=OUTCOME_COL[0], lw=1.2),
               Line2D([], [], color=OUTCOME_COL[1], lw=1.2), Line2D([], [], color="#666666", lw=0.7, ls=":"),
               plt.Rectangle((0, 0), 1, 1, color="#efefef")]
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    fig.legend(handles, ["real", "CESN, SAFE", "CESN, PAIN", "outcome mean", "observed"],
               loc="upper center", ncol=5, fontsize=5, bbox_to_anchor=(0.5, 0.0), columnspacing=0.8, handlelength=1.4)
    save(fig, f"forecast_joints_{round(100 * n / T)}pct")


def forecast_gif(n=None, fps=5, stride=1):
    """GIF of the forecast_example episodes (same selection rule): real | CESN for each outcome, every step. The
    first 30 % is observed (red frame border, 'observed'); then the CESN generates on its own ('CESN forecast')."""
    from PIL import Image, ImageDraw
    from CLEAVER_OPTIMIZED.autoencoder.compare import decode_seq
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    from CLEAVER_OPTIMIZED import data as D
    from CLEAVER_OPTIMIZED.goal_inversion import common as C
    from CLEAVER_OPTIMIZED.visuomotor import data as V
    from CLEAVER_OPTIMIZED.visuomotor import experiments as E
    from CLEAVER_OPTIMIZED.visuomotor import inversion as I
    import h5py
    n = n or E.N_OP
    dev = torch.device("cuda")
    sets, info, space = V.load(dev)
    m = E.build(cfg.SEED, dev, sets)
    ep, T = sets["test"], V.T
    lab, goal_m = E.invert(m, ep, space, (n,), ("z", "q"))["est"][n]
    with torch.no_grad():
        pred = m.run(E.ctx(m, ep, lab, space.to_n(goal_m).float()), T, E._obs_dict(ep, ("z", "q")), n=n)
    qp = V.q_physical(pred[..., E.NZ:], info).cpu().numpy()
    err = np.rad2deg(np.abs(qp[:, n:, :7] - ep["q"][:, n:, :7])).mean((1, 2))
    picks = []
    for k in (0, 1):
        idx = np.flatnonzero(ep["label"] == k)
        picks.append(idx[np.argsort(err[idx])[len(idx) // 2]])
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    S, pad, head = 256, 8, 22
    real_all, gen_all, names = [], [], []
    with h5py.File(V.SOURCES["test"], "r") as f:
        for j in picks:
            rgb = V.raw_frames(f[ep["keys"][j]]["rgb"][()])
            ref = D.to_tensor(rgb[:1], "cuda")
            zst = torch.as_tensor(ep["static"][j], device=dev)[None]
            with torch.no_grad():
                dec = decode_seq(ae, ref, zst, pred[j, :, :E.NZ] * float(info["dynamic_scale"]) + zm).cpu().numpy()
            gen = (np.clip(dec.transpose(0, 2, 3, 1), 0, 1) * 255).astype(np.uint8)
            gen[:n] = rgb[:n]  # observed part: the CESN is fed the real frames
            real_all.append(rgb)
            gen_all.append(gen)
            g = 1000 * np.linalg.norm(goal_m[j] - ep["xy"][j])
            names.append(f"{('safe', 'pain')[ep['label'][j]]} (inferred: {('safe', 'pain')[lab[j]]}, goal error {g:.0f} mm)")
    W = 2 * S + 3 * pad
    H = len(picks) * (S + head + pad) + pad + head
    frames = []
    for t in list(range(0, T, stride)) + ([T - 1] if (T - 1) % stride else []):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        phase = "observed (fed to the CESN)" if t < n else "CESN forecast (autonomous)"
        d.text((pad, 4), f"step {t + 1}/{T}   {phase}", fill=(25, 25, 25))
        for r, j in enumerate(picks):
            y0 = head + r * (S + head + pad)
            d.text((pad, y0 + 4), names[r], fill=(25, 25, 25))
            for c, (img, title) in enumerate(((real_all[r][t], "real"), (gen_all[r][t], "CESN"))):
                x0, yy = pad + c * (S + pad), y0 + head
                im.paste(Image.fromarray(img), (x0, yy))
                col = (236, 70, 71) if t < n else ((37, 125, 224) if c == 1 else (120, 120, 120))
                d.rectangle([x0 - 2, yy - 2, x0 + S + 1, yy + S + 1], outline=col, width=2)
                d.text((x0 + 4, yy + 4), title, fill=(255, 255, 255))
        frames.append(im)
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / f"forecast_example_{round(100 * n / T)}pct.gif"
    pal = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print("saved", path, flush=True)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("saved", FIG / f"{name}.png", flush=True)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["forecast_vs_observed", "inversion", "forecast_frames", "forecast_joints"]
    for w in which:  # e.g. forecast_gif:23  -> observe 23 steps
        name, _, arg = w.partition(":")
        globals()[name](*([int(arg)] if arg else []))
