"""Experiments of the visuomotor CESN (plan: reproduction, inversion, cross-modal, generalisation, efficiency).

Protocol as in the vision paper: fitted on train, nothing chosen on test; reported on validation (selection),
test (held-out grid) and off-grid (unseen goals = generalisation, experiment 4 is part of every experiment).

    python -m CLEAVER_OPTIMIZED.visuomotor.experiments select     (reservoir size x joint gain, validation; run first)
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments forecast   [--seeds 42 1 2 3 4] [--images]   (MAIN experiment)
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments reproduce  [--seeds 42 1 2 3 4] [--images]
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments inversion  [--seeds ...] [--methods grid adam adam_warm]
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments crossmodal [--seeds ...] [--images]
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments efficiency [--sizes 250 500 1000 1500 2000 3000]
    python -m CLEAVER_OPTIMIZED.visuomotor.experiments smoke      (tiny end-to-end check)
-> outputs/final/visuomotor[_<AE run>]/<experiment>/{rows.csv, mean.csv}

1 reproduce   true context, nothing observed: the CESN generates z_d and q together for the whole episode.
              Joint error in degrees, gripper error in mm, latent NRMSE, (images: MSE of decoded frames at 256 px).
              Reference: mean training trajectory of the same outcome.
2 inversion   outcome + goal from a prefix of n steps observing vision, joints or both; grid vs gradient
              (accuracy, goal error, seconds, state updates).
3 crossmodal  one modality observed, the other generated. Context inferred from the observed modality (adam_warm
              on the first 30 %) or true (reference). 'prefix': observed during the first 30 % only, then all
              autonomous; 'stream': observed during the whole episode. Error of the generated modality over the
              whole episode.
5 efficiency  reservoir sizes: trainable parameters, fit time, generation time per step, quality on validation.
"""
import argparse
import time

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.grid_k import mean_rows
from CLEAVER_OPTIMIZED.visuomotor import data as V
from CLEAVER_OPTIMIZED.visuomotor import inversion as I
from CLEAVER_OPTIMIZED.experiments import genuine_generalisation as G
from CLEAVER_OPTIMIZED.visuomotor.model import NQ, NZ, VisuomotorCESN, interval

OUT = cfg.OUT / "final" / (("visuomotor" if C.AE_RUN == cfg.AE_RUN else f"visuomotor_{C.AE_RUN}")
                           + (f"_s{V.STRIDE}" if V.STRIDE > 1 else ""))
SETS = ("validation", "test", "offgrid")
T_EP = V.T  # steps per episode (222, or 56 with CESN_STRIDE=4)
S = V.steps  # full-rate prefix length -> steps at the current stride (same observed time)
NS = tuple(S(n) for n in (10, 23, 45, 67, 111))  # 5, 10, 20, 30, 50 % of the episode
N_ID = S(23)  # 10 %: second prefix scored by the selections
N_CTX = S(67)  # 30 % of the episode: used by the validation selections
N_OP = S(45)   # 20 % of the episode, the paper's operating point: context inferred from this prefix in crossmodal,
               # optimizers and efficiency (their 30 % results are kept in <folder>_30pct)
OBS = {"vision": ("z",), "joints": ("q",), "vision+joints": ("z", "q")}


# ------------------------------------------------------------------ metrics
def modality_errors(pred, ep, info, t0=0):
    """Errors of a prediction [B, T, NZ+NQ] on steps t >= t0."""
    out = {}
    pz, pq = pred[:, t0:, :NZ], pred[:, t0:, NZ:]
    out["z_nrmse"] = float((pz - ep["zn"][:, t0:]).square().mean().sqrt())
    q = V.q_physical(pq, info)
    qt = torch.as_tensor(ep["q"][:, t0:], device=q.device)
    out["joint_deg"] = float(torch.rad2deg((q[..., :7] - qt[..., :7]).abs()).mean())
    out["joint_deg_final"] = float(torch.rad2deg((q[:, -1, :7] - qt[:, -1, :7]).abs()).mean())
    # gripper opening = sum of the two finger joints
    out["gripper_mm"] = float(1000 * (q[..., 7:9].sum(-1) - qt[..., 7:9].sum(-1)).abs().mean())
    out.update(closing_time(q[..., 7:9].sum(-1), torch.as_tensor(ep["q"], device=q.device)[..., 7:9].sum(-1), t0))
    return out


def closing_time(g_pred, g_full, t0):
    """Gripper closing time: first step at which the opening (sum of the fingers) falls below the midpoint between
    the episode's real open and closed values; predicted vs real, on steps t >= t0. Measures WHEN the gripper closes,
    independently of how sharply (valid for fast or slow closing). Episodes whose real closing happened before t0
    are excluded (nothing left to forecast); a prediction that never crosses counts as closing at the last step and
    is also reported as never_closes."""
    mid = (g_full.amax(1) + g_full.amin(1)) / 2
    real = g_full[:, t0:] < mid[:, None]
    pred = g_pred < mid[:, None]
    T = real.shape[1]
    first = lambda b: torch.where(b.any(1), b.float().argmax(1), torch.full_like(b[:, 0], T, dtype=torch.float))
    tr, tp = first(real), first(pred)
    keep = real.any(1) & ~real[:, 0]
    if not keep.any():
        nan = float("nan")
        return dict(close_err_steps=nan, close_bias_steps=nan, never_closes_pct=nan)
    d = (tp - tr)[keep]
    return dict(close_err_steps=float(d.abs().mean()), close_bias_steps=float(d.mean()),
                never_closes_pct=100 * float((~pred.any(1))[keep].float().mean()))


def image_mse(pred, ep, info, set_name, t0=0):
    """MSE x1e3 of the decoded frames vs the real frames (256 px), steps t >= t0."""
    import h5py
    from CLEAVER_OPTIMIZED import data as D
    from CLEAVER_OPTIMIZED.autoencoder.compare import decode_seq, image_errors
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    S = getattr(ae, "image_size", 256)
    zm = torch.as_tensor(info["dynamic_mean"], device=pred.device, dtype=torch.float32)
    zs = float(info["dynamic_scale"])
    errs = []
    with h5py.File(V.SOURCES[set_name], "r") as f:
        for j, key in enumerate(ep["keys"]):
            rgb = f[key]["rgb"][()]
            real = D.to_tensor(V.raw_frames(rgb)[t0:], "cuda")
            ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            ref_s = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda", S)
            zst = torch.as_tensor(ep["static"][j], device=pred.device)[None]
            dec = decode_seq(ae, ref, zst, pred[j, t0:, :NZ] * zs + zm)
            errs.append(image_errors(dec, real, ref)[0])
    return 1e3 * float(np.mean(errs))


def outcome_mean(tr, labels):
    """Reference: mean normalised training trajectory of the given outcome, [B, T, NZ+NQ]."""
    Y = torch.cat([tr["zn"], tr["qn"]], -1)
    lab = torch.as_tensor(tr["label"], device=Y.device)
    means = torch.stack([Y[lab == k].mean(0) for k in (0, 1)])
    return means[torch.as_tensor(labels, device=Y.device).long()]


SELECTED = OUT / "select" / "selected.json"
FIT_KEYS = ("ridge", "training", "rounds")


SELECTED_REGIMES = OUT / "select_regimes" / "selected.json"
SELECTED_SIZE = OUT / "select_size_rounds" / "selected.json"


def chosen():
    """Reservoir size, joint gain, ridge and training regime chosen on validation: by `select_regimes` if it has run,
    else by `select` (defaults before either)."""
    import json
    for path in (SELECTED_SIZE, SELECTED_REGIMES, SELECTED):
        if path.exists():
            d = json.loads(path.read_text())
            return {k: d.get(k, 1) for k in ("n", "gain_q", "ridge", "training", "rounds")} | dict(
                leak=d.get("leak", cfg.LEAK_RATE))
    return dict(n=cfg.RESERVOIR_SIZE, gain_q=1.0, ridge=cfg.RIDGE, training="tf", rounds=1, leak=cfg.LEAK_RATE)


def build(seed, dev, sets, **kw):
    """Selected CESN fitted on train, with the inverse maps of the main inversion (ridge chosen on validation)."""
    hp = chosen() | kw
    fit = {k: hp.pop(k) for k in FIT_KEYS}
    m = VisuomotorCESN(dev, seed, **hp).fit(sets["train"], **fit)
    return I.fit_inverse(m, sets["train"], sets["validation"])


# ------------------------------------------------------------------ main inversion
# Amortised + joint continuous inversion (professor, 2026-12-10): inverse map -> one start -> L-BFGS on
# (alpha, goal). Its iteration budget is chosen in `optimizers` (validation); until then MAIN_ITERS_DEFAULT.
MAIN_INV, MAIN_ITERS_DEFAULT = "inverse_joint", 5
SELECTED_ITERS = OUT / "optimizers" / "selected.json"


def main_iters():
    import json
    return int(json.loads(SELECTED_ITERS.read_text())["iters"]) if SELECTED_ITERS.exists() else MAIN_ITERS_DEFAULT


def invert(m, ep, space, ns, mods):
    return I.METHODS[MAIN_INV](m, ep, space, ns, mods, iters=main_iters())


def ctx(model, ep, label, goal_n):
    return model.context(torch.as_tensor(label, device=goal_n.device), ep["static_n"], goal_n)


def write(name, rows, keys, group):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    cesn.csv_write(d / "rows.csv", rows)
    cesn.csv_write(d / "mean.csv", mean_rows(rows, keys, group))
    print("saved", d, flush=True)


# ------------------------------------------------------------------ 1 reproduction
@torch.no_grad()
def reproduce(sets, info, space, seeds, images, dev):
    rows = []
    for seed in seeds:
        m = build(seed, dev, sets)
        for name in SETS:
            ep = sets[name]
            for method in ("cesn_true_context", "outcome_mean"):
                if method == "outcome_mean":
                    pred = outcome_mean(sets["train"], ep["label"])
                else:
                    pred = m.run(ctx(m, ep, ep["label"], ep["xyn"]), T_EP)
                row = dict(seed=seed, set=name, method=method, **modality_errors(pred, ep, info))
                if images:
                    row["image_mse_e3"] = image_mse(pred, ep, info, name)
                rows.append(row)
                print(row, flush=True)
    write("reproduce", rows, [k for k in rows[0] if k not in ("seed", "set", "method")], ("set", "method"))


# ------------------------------------------------------------------ MAIN: autonomous forecast with the inferred context
FORECAST_NS = tuple(S(n) for n in (23, 45, 67, 111))  # 10, 20, 30, 50 % of the episode


class ImageScorer:
    """Decoded-frame MSE x1e3 at 256 px (whole frame, moving region), real frames cached in RAM once per set."""

    def __init__(self, info, dev):
        from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
        self.ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
        self.zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
        self.zs = float(info["dynamic_scale"])
        self.cache = {}

    def frames(self, name, ep):
        if name not in self.cache:
            import h5py
            with h5py.File(V.SOURCES[name], "r") as f:
                rgb = np.stack([V.raw_frames(f[k]["rgb"]) for k in ep["keys"]])
            self.cache = {name: rgb}  # [B, T, 256, 256, 3] uint8, one set at a time
        return self.cache[name]

    @torch.no_grad()
    def __call__(self, pred, ep, name, t0):
        from CLEAVER_OPTIMIZED import data as D
        from CLEAVER_OPTIMIZED.autoencoder.compare import decode_seq, image_errors
        rgb = self.frames(name, ep)
        errs = []
        for j in range(len(ep["keys"])):
            ref = D.to_tensor(rgb[j, :1], "cuda")
            real = D.to_tensor(rgb[j, t0:], "cuda")
            zst = torch.as_tensor(ep["static"][j], device=pred.device)[None]
            dec = decode_seq(self.ae, ref, zst, pred[j, t0:, :NZ] * self.zs + self.zm)
            errs.append(image_errors(dec, real, ref))
        e = 1e3 * np.mean(errs, 0)
        return dict(image_mse_e3=float(e[0]), image_mse_moving_e3=float(e[1]))


def most_similar(tr, ep, labels, goal_n):
    """Reference: the training trajectory of the inferred outcome with the closest scene (z_static, goal)."""
    Y = torch.cat([tr["zn"], tr["qn"]], -1)
    out = []
    for i in range(len(labels)):
        cand = np.flatnonzero(tr["label"] == labels[i])
        a = torch.cat([tr["static_n"][cand] / 128 ** .5, tr["xyn"][cand] / 2 ** .5], 1)
        b = torch.cat([ep["static_n"][i:i + 1] / 128 ** .5, goal_n[i:i + 1].float() / 2 ** .5], 1)
        out.append(Y[cand[int(torch.cdist(b, a).argmin())]])
    return torch.stack(out)


def freeze(ep, mods, n, mean_pred):
    """Reference: hold the last observation of the observed modalities; unobserved ones from the outcome mean."""
    p = mean_pred.clone()
    if "z" in mods:
        p[:, :, :NZ] = ep["zn"][:, n - 1:n]
    if "q" in mods:
        p[:, :, NZ:] = ep["qn"][:, n - 1:n]
    return p


def forecast(sets, info, space, seeds, images, dev, set_names=("validation", "test", "offgrid"), folder="forecast"):
    """Observe the first n steps (vision, joints or both), infer outcome + goal (L-BFGS), then the CESN generates
    the rest of the episode on its own (both modalities). Errors on the generated part t >= n. References:
    outcome mean, most similar training scene, freeze last observation, CESN with the wrong outcome, CESN with
    the true context (reference only). Restartable per seed (forecast/seed<s>.csv)."""
    import csv
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    scorer = ImageScorer(info, dev) if images else None
    T = T_EP
    for seed in seeds:
        path = d / f"seed{seed}.csv"
        if path.exists():
            print(f"seed {seed}: done, skipped", flush=True)
            continue
        m = build(seed, dev, sets)
        rows = []
        for name in set_names:
            ep = sets[name]
            for obs_name, mods in OBS.items():
                inv = invert(m, ep, space, FORECAST_NS, mods)
                obs = _obs_dict(ep, mods)
                for n in FORECAST_NS:
                    lab, goal_m = inv["est"][n]
                    goal_n = space.to_n(goal_m).float()
                    r, _ = C.summarise(ep, space, n, lab, goal_m)
                    with torch.no_grad():
                        mean_pred = outcome_mean(sets["train"], lab)
                        preds = {
                            "cesn_inferred": m.run(ctx(m, ep, lab, goal_n), T, obs, n=n),
                            "cesn_wrong_outcome": m.run(ctx(m, ep, 1 - lab, goal_n), T, obs, n=n),
                            "outcome_mean": mean_pred,
                            "most_similar_scene": most_similar(sets["train"], ep, lab, goal_n),
                            "freeze_last": freeze(ep, mods, n, mean_pred),
                            "cesn_true_context": m.run(ctx(m, ep, ep["label"], ep["xyn"]), T, obs, n=n),
                        }
                    for method, pred in preds.items():
                        row = dict(seed=seed, set=name, observed=obs_name, n=n, method=method, acc=r["acc"],
                                   goal_err_mm=r["goal_err_mm"], **modality_errors(pred, ep, info, t0=n))
                        if scorer:
                            row.update(scorer(pred, ep, name, n))
                        rows.append(row)
                    cur = {x["method"]: x for x in rows[-len(preds):]}
                    print(f"seed {seed} {name} {obs_name} n={n}: acc {r['acc']:.0f}% goal {r['goal_err_mm']:.1f} mm | "
                          f"joint deg CESN {cur['cesn_inferred']['joint_deg']:.2f} mean {cur['outcome_mean']['joint_deg']:.2f} "
                          f"true {cur['cesn_true_context']['joint_deg']:.2f} | z CESN {cur['cesn_inferred']['z_nrmse']:.2f} "
                          f"mean {cur['outcome_mean']['z_nrmse']:.2f}", flush=True)
        cesn.csv_write(path, rows)
    rows = []
    for p in sorted(d.glob("seed*.csv")):
        with open(p) as f:
            rows += [{k: (float(v) if k not in ("set", "observed", "method") else v) for k, v in r.items()}
                     for r in csv.DictReader(f)]
    keys = [k for k in rows[0] if k not in ("seed", "set", "observed", "n", "method")]
    cesn.csv_write(d / "rows.csv", rows)
    cesn.csv_write(d / "mean.csv", mean_rows(rows, keys, ("set", "observed", "n", "method")))
    print("saved", d, flush=True)


def _obs_dict(ep, mods):
    return {m: (ep["zn"] if m == "z" else ep["qn"]) for m in mods}


# ------------------------------------------------------------------ unimodal ablation (validation only, internal check)
def unimodal(sets, info, space, seeds, dev):
    """Does the visuomotor CESN lose anything against single-modality CESNs on the same reservoir and regime?
    Validation only (internal check, not for the paper). Models: the selected visuomotor CESN, a vision-only and a
    joints-only CESN (same size, ridge, regime; the other modality neither fed back nor trained on) and the vision
    CESN of the earlier paper (vision only, teacher forced, cfg reservoir and ridge). Each model observes what it can
    (vision, joints, or both for the visuomotor one); context inferred by L-BFGS at each prefix, then autonomous
    generation of the rest; errors on t >= n of the modalities the model generates."""
    hp = chosen()
    models = {
        "visuomotor": dict(),
        "vision_only": dict(mods=("z",)),
        "joints_only": dict(mods=("q",)),
        "vision_paper_cesn": dict(mods=("z",), n=cfg.RESERVOIR_SIZE, ridge=cfg.RIDGE, training="tf", rounds=1),
    }
    ep, T = sets["validation"], T_EP
    scorer = ImageScorer(info, dev)
    rows = []
    for seed in seeds:
        for name, kw in models.items():
            m = build(seed, dev, sets, **kw)
            for obs_name, mods in OBS.items():
                if not set(mods) <= set(m.mods):
                    continue
                inv = invert(m, ep, space, FORECAST_NS, mods)
                for n in FORECAST_NS:
                    lab, goal_m = inv["est"][n]
                    r, _ = C.summarise(ep, space, n, lab, goal_m)
                    with torch.no_grad():
                        pred = m.run(ctx(m, ep, lab, space.to_n(goal_m).float()), T, _obs_dict(ep, mods), n=n)
                    e = modality_errors(pred, ep, info, t0=n)
                    row = dict(seed=seed, model=name, observed=obs_name, n=n, acc=r["acc"], goal_err_mm=r["goal_err_mm"],
                               trainable_params=m.trainable_parameters(), z_nrmse="", image_mse_e3="", joint_deg="",
                               gripper_mm="", close_err_steps="")
                    if "z" in m.mods:
                        row.update(z_nrmse=e["z_nrmse"], image_mse_e3=scorer(pred, ep, "validation", n)["image_mse_e3"])
                    if "q" in m.mods:
                        row.update({k: e[k] for k in ("joint_deg", "gripper_mm", "close_err_steps")})
                    rows.append(row)
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    write("unimodal", rows, ("acc", "goal_err_mm", "trainable_params", "z_nrmse", "image_mse_e3", "joint_deg",
                             "gripper_mm", "close_err_steps"), ("model", "observed", "n"))


# ------------------------------------------------------------------ 6 GRU / LSTM baseline
TUNE_HIDDEN, TUNE_LR, TUNE_WD, TUNE_SEEDS, TUNE_N = (64, 128, 256), (1e-3, 3e-3), (0.0, 1e-4), (42, 1, 2), N_OP
BASE_TUNED = OUT / "baseline_tune" / "selected.json"


def tune_baseline(sets, info, space, kinds, dev):
    """Hyperparameters of the GRU / LSTM baselines on validation only (the CESN's size, ridge and regime were also
    chosen on validation). Grid: hidden TUNE_HIDDEN x learning rate TUNE_LR x weight decay TUNE_WD, seeds TUNE_SEEDS.
    Score (fixed before running, user 2026-12-07): forecast at TUNE_N steps (20 %), vision + joints observed, context
    inferred by L-BFGS; the configuration with the lowest sum of goal error, arm joint error and image MSE, each
    relative to its best value over the kind's grid. Restartable per configuration."""
    import csv
    import itertools
    import json
    from CLEAVER_OPTIMIZED.visuomotor import rnn
    d = OUT / "baseline_tune"
    d.mkdir(parents=True, exist_ok=True)
    scorer = ImageScorer(info, dev)
    ep, T, n = sets["validation"], T_EP, TUNE_N
    for kind, H, lr, wd in itertools.product(kinds, TUNE_HIDDEN, TUNE_LR, TUNE_WD):
        path = d / f"{kind}_h{H}_lr{lr:g}_wd{wd:g}.csv"
        if path.exists():
            continue
        rows = []
        for seed in TUNE_SEEDS:
            m = rnn.RNNBaseline(kind, dev, seed, hidden=H, lr=lr, weight_decay=wd)
            tr = m.fit(sets["train"], ep, log=lambda s: None)
            lab, goal_m = I.lbfgs(m, ep, space, (n,), ("z", "q"), iters=INV_ITERS)["est"][n]
            r, _ = C.summarise(ep, space, n, lab, goal_m)
            with torch.no_grad():
                pred = m.run(ctx(m, ep, lab, space.to_n(goal_m).float()), T, _obs_dict(ep, ("z", "q")), n=n)
            e = modality_errors(pred, ep, info, t0=n)
            rows.append(dict(kind=kind, hidden=H, lr=lr, weight_decay=wd, seed=seed, params=m.trainable_parameters(),
                             train_seconds=tr["train_seconds"], epochs=tr["epochs"], acc=r["acc"],
                             goal_err_mm=r["goal_err_mm"], joint_deg=e["joint_deg"],
                             image_mse_e3=scorer(pred, ep, "validation", n)["image_mse_e3"]))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        cesn.csv_write(path, rows)
    rows = []
    for p in sorted(d.glob("*_h*_lr*_wd*.csv")):
        with open(p) as f:
            rows += [{k: (v if k == "kind" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    keys = ("params", "train_seconds", "epochs", "acc", "goal_err_mm", "joint_deg", "image_mse_e3")
    means = mean_rows(rows, keys, ("kind", "hidden", "lr", "weight_decay"))
    cesn.csv_write(d / "rows.csv", rows)
    cesn.csv_write(d / "mean.csv", means)
    sk = ("goal_err_mm", "joint_deg", "image_mse_e3")
    out = json.loads(BASE_TUNED.read_text()) if BASE_TUNED.exists() else {}
    for kind in sorted({r["kind"] for r in means}):
        mk = [r for r in means if r["kind"] == kind]
        best = {k: min(r[k] for r in mk) for k in sk}
        pick = min(mk, key=lambda r: sum(r[k] / best[k] for k in sk))
        out[kind] = dict(hidden=int(pick["hidden"]), lr=pick["lr"], weight_decay=pick["weight_decay"],
                         scores={k: pick[k] for k in sk}, best=best, configurations=len(mk))
        print("selected", kind, out[kind], flush=True)
    out["rule"] = tune_baseline.__doc__
    BASE_TUNED.write_text(json.dumps(out, indent=2))



def baseline(sets, info, space, seeds, kinds, dev, set_names=("validation", "test", "offgrid")):
    """Visuomotor CESN vs GRU / LSTM (visuomotor/rnn.py) in the main experiment (autonomous forecast with the
    inferred context) plus cost: trainable parameters, training seconds, inversion seconds per episode (L-BFGS,
    the 4 forecast prefixes), generation ms per step. Same inversion, observation modes, prefixes and metrics as
    `forecast`; rows with the inferred and the true context. Restartable per (kind, seed)."""
    import csv
    from CLEAVER_OPTIMIZED.visuomotor import rnn
    import json
    tuned = json.loads(BASE_TUNED.read_text()) if BASE_TUNED.exists() else {}
    d = OUT / ("baseline_tuned" if tuned else "baseline")
    d.mkdir(parents=True, exist_ok=True)
    scorer = ImageScorer(info, dev)
    T = T_EP
    for kind in kinds:
        for seed in seeds:
            path = d / f"{kind}_seed{seed}.csv"
            if path.exists():
                continue
            if kind == "cesn":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m = build(seed, dev, sets)
                torch.cuda.synchronize()
                train = dict(train_seconds=time.perf_counter() - t0, epochs=0, best_validation_mse="")
            else:
                hp = tuned.get(kind, {})
                m = rnn.RNNBaseline(kind, dev, seed, hidden=hp.get("hidden"), lr=hp.get("lr", rnn.LR),
                                    weight_decay=hp.get("weight_decay", 0.0))
                train = m.fit(sets["train"], sets["validation"], log=lambda s: print(s, flush=True))
                torch.save(m.state_dict(), d / f"{kind}_seed{seed}.pt")
                I.fit_inverse(m, sets["train"], sets["validation"])  # same inversion as the CESN
            with torch.no_grad():
                ep = sets["validation"]
                c1 = ctx(m, {"static_n": ep["static_n"][:1]}, ep["label"][:1], ep["xyn"][:1])
                m.run(c1, 10)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.run(c1, T)
                torch.cuda.synchronize()
                step_ms = 1e3 * (time.perf_counter() - t0) / T
            rows = []
            for name in set_names:
                ep = sets[name]
                for obs_name, mods in OBS.items():
                    inv = invert(m, ep, space, FORECAST_NS, mods)
                    for n in FORECAST_NS:
                        lab, goal_m = inv["est"][n]
                        r, _ = C.summarise(ep, space, n, lab, goal_m)
                        contexts = {"inferred": (lab, space.to_n(goal_m).float()), "true": (ep["label"], ep["xyn"])}
                        for cname, (l, g) in contexts.items():
                            with torch.no_grad():
                                pred = m.run(ctx(m, ep, l, g), T, _obs_dict(ep, mods), n=n)
                            row = dict(kind=kind, seed=seed, set=name, observed=obs_name, n=n, context=cname,
                                       acc=r["acc"], goal_err_mm=r["goal_err_mm"],
                                       **modality_errors(pred, ep, info, t0=n), **scorer(pred, ep, name, n),
                                       trainable_params=m.trainable_parameters(), **train,
                                       inv_seconds_per_episode=inv["seconds"] / len(ep["keys"]),
                                       generation_ms_per_step=step_ms)
                            rows.append(row)
                    x = rows[-2 * len(FORECAST_NS)::2]
                    print(f"{kind} seed {seed} {name} {obs_name}: " + " | ".join(
                        f"n={x_['n']} goal {x_['goal_err_mm']:.1f} joint {x_['joint_deg']:.2f} img {x_['image_mse_e3']:.2f}"
                        for x_ in x), flush=True)
            cesn.csv_write(path, rows)
    rows = []
    for p in sorted(d.glob("*_seed*.csv")):
        with open(p) as f:
            rows += [{k: (v if k in ("kind", "set", "observed", "context") or v == "" else float(v)) for k, v in r.items()}
                     for r in csv.DictReader(f)]
    keys = [k for k in rows[0] if k not in ("kind", "seed", "set", "observed", "n", "context")]
    write(d.name, rows, keys, ("kind", "set", "observed", "n", "context"))


# ------------------------------------------------------------------ 2 inversion
# iteration budgets chosen in `optimizers` (validation): the smallest that reach the grid's error
INV_BUDGET = {"lbfgs": dict(iters=10), "adam": dict(iters=20), "joint_center": dict(iters=10)}


def budget():
    return INV_BUDGET | {"inverse_joint": dict(iters=main_iters())}


def inversion(sets, info, space, seeds, methods, dev, ns=NS):
    rows = []
    for seed in seeds:
        m = build(seed, dev, sets)
        for name in SETS:
            ep = sets[name]
            for obs_name, mods in OBS.items():
                for method in methods:
                    res = I.METHODS[method](m, ep, space, ns, mods, **budget().get(method, {}))
                    for n in ns:
                        r, _ = C.summarise(ep, space, n, *res["est"][n])
                        rows.append(dict(seed=seed, set=name, observed=obs_name, method=method, n=n, acc=r["acc"],
                                         goal_err_mm=r["goal_err_mm"], seconds_per_episode=res["seconds"] / len(ep["keys"]),
                                         updates_per_episode=res["updates"]))
                    show = {n: (round(r["acc"]), round(r["goal_err_mm"], 1)) for n, r in
                            ((x["n"], x) for x in rows[-len(ns):])}
                    print(f"seed {seed} {name} {obs_name} {method}: {show} {res['seconds']:.1f}s", flush=True)
    write("inversion", rows, ("acc", "goal_err_mm", "seconds_per_episode", "updates_per_episode"),
          ("set", "observed", "method", "n"))


# ------------------------------------------------------------------ 3 cross-modal
def crossmodal(sets, info, space, seeds, images, dev):
    rows = []
    for seed in seeds:
        m = build(seed, dev, sets)
        for name in SETS:
            ep = sets[name]
            for src, tgt in (("z", "q"), ("q", "z")):
                inv = invert(m, ep, space, (N_OP,), (src,))["est"][N_OP]
                contexts = {"inferred": (inv[0], space.to_n(inv[1])), "true": (ep["label"], ep["xyn"])}
                obs = {src: ep["zn"] if src == "z" else ep["qn"]}
                for cname, (lab, g) in contexts.items():
                    for mode, n in (("prefix", N_OP), ("stream", T_EP)):
                        with torch.no_grad():
                            pred = m.run(ctx(m, ep, lab, g.float()), T_EP, obs, n=n)
                        e = modality_errors(pred, ep, info)
                        row = dict(seed=seed, set=name, observed=src, generated=tgt, context=cname, mode=mode)
                        if tgt == "q":
                            row.update({k: e[k] for k in ("joint_deg", "joint_deg_final", "gripper_mm",
                                                          "close_err_steps", "close_bias_steps", "never_closes_pct")})
                        else:
                            row.update(z_nrmse=e["z_nrmse"])
                            if images:
                                row["image_mse_e3"] = image_mse(pred, ep, info, name)
                        rows.append(row)
                        print(row, flush=True)
    keys = ("joint_deg", "joint_deg_final", "gripper_mm", "close_err_steps", "close_bias_steps", "never_closes_pct",
            "z_nrmse") + (("image_mse_e3",) if images else ())
    rows = [{**{k: "" for k in keys}, **r} for r in rows]  # q-target and z-target rows have different columns
    write("crossmodal", rows, keys, ("set", "observed", "generated", "context", "mode"))


# ------------------------------------------------------------------ optimiser comparison (validation only)
OPT_CONFIGS = ([("lbfgs", dict(iters=k)) for k in (5, 10, 20)] + [("adam", dict(iters=k)) for k in (20, 40)]
               + [("joint_center", dict(iters=k)) for k in (5, 10, 20)] + [("inverse", dict())]
               + [("inverse_joint", dict(iters=k)) for k in (3, 5, 10, 20)])
OPT_TOL_MM = 1.0


def optimizers(sets, info, space, dev, seeds=(cfg.SEED,), ns=(N_OP,)):
    """Search methods on the selected CESN (validation, mean over seeds): exhaustive grid (reference), L-BFGS / Adam
    with 2 labels x 3 x 3 starts (18 runs per episode), joint continuous (alpha, goal) L-BFGS from one start at the
    centre, the inverse map alone, and inverse map + joint L-BFGS (the main method). Cost: wall time per episode and
    loss evaluations. Selects the iteration budget of the main method (rule fixed before running): the fewest
    iterations whose goal error at N_OP with vision + joints is within OPT_TOL_MM of the best inverse_joint budget
    and whose accuracy is the best."""
    import json
    rows = []
    ep = sets["validation"]
    for seed in seeds:
        m = build(seed, dev, sets)
        for obs_name, mods in OBS.items():
            runs = [("grid", {}, I.grid(m, ep, space, ns, mods))]
            for name, kw in OPT_CONFIGS:
                runs.append((name, kw, I.METHODS[name](m, ep, space, ns, mods, **kw)))
            for name, kw, res in runs:
                for n in ns:
                    r, _ = C.summarise(ep, space, n, *res["est"][n])
                    rows.append(dict(seed=seed, observed=obs_name, method=name, iters=kw.get("iters", 0), n=n,
                                     acc=r["acc"], goal_err_mm=r["goal_err_mm"],
                                     seconds_per_episode=res["seconds"] / len(ep["keys"]),
                                     evaluations=res.get("evaluations", 0)))
                print(f"seed {seed} {obs_name:13s} {name:13s} it{kw.get('iters', 0):3d}: goal@{ns[-1]} "
                      f"{rows[-1]['goal_err_mm']:5.1f} mm acc {rows[-1]['acc']:.0f}% "
                      f"{1e3 * res['seconds'] / len(ep['keys']):.1f} ms/ep", flush=True)
    write("optimizers", rows, ("acc", "goal_err_mm", "seconds_per_episode", "evaluations"),
          ("observed", "method", "iters", "n"))
    means = mean_rows(rows, ("acc", "goal_err_mm", "seconds_per_episode"), ("observed", "method", "iters", "n"))
    cand = [r for r in means if r["method"] == "inverse_joint" and r["observed"] == "vision+joints" and r["n"] == N_OP]
    acc = max(r["acc"] for r in cand)
    best = min(r["goal_err_mm"] for r in cand if r["acc"] == acc)
    pick = min((r for r in cand if r["acc"] == acc and r["goal_err_mm"] <= best + OPT_TOL_MM), key=lambda r: r["iters"])
    SELECTED_ITERS.write_text(json.dumps(dict(iters=int(pick["iters"]), goal_err_mm=pick["goal_err_mm"], acc=acc,
                                              best_goal_err_mm=best, seeds=list(seeds), rule=optimizers.__doc__), indent=2))
    print("selected iterations", int(pick["iters"]), flush=True)


# ------------------------------------------------------------------ 0 selection (validation only)
SELECT_SIZES = (1500, 2000, 3000)
SELECT_RIDGES = (10.0, 30.0, 100.0, 300.0)
SELECT_TRAINING = ("tf", "closed_loop")
SELECT_GAINS = (1.0, 3.0)
TOL_MM, TOL_DEG = 2.0, 0.2
INV_METHOD, INV_ITERS = "lbfgs", 10


def select(sets, info, space, dev, ridges=SELECT_RIDGES, append=False):
    """Reservoir size x ridge x training regime x joint gain, on validation only.

    Score per configuration: goal error at 30 % averaged over the three observation modes (vision, joints, both;
    L-BFGS, 10 iterations) and the joint error of autonomous reproduction (true context). Candidates: within TOL_MM
    of the best goal score AND within TOL_DEG of the best reproduction; among them the cheapest (smallest reservoir,
    then teacher forcing before closed loop), ties broken by the goal score. If no configuration meets both
    tolerances, the one with the lowest sum of the two scores relative to their best values is taken.
    History: a first selection (goal error with both modalities only, online Adam) was discarded because that
    optimiser did not converge and the criterion ignored single-modality inversion (decided 2026-12-07)."""
    import csv
    import itertools
    import json
    rows = []
    if append and (OUT / "select" / "rows.csv").exists():  # extend an earlier grid; the rule is applied to the union
        with open(OUT / "select" / "rows.csv") as f:
            for r in csv.DictReader(f):
                rows.append({k: (v if k == "training" else (int(float(v)) if k in ("n", "trainable_params") else float(v)))
                             for k, v in r.items()})
        print(f"loaded {len(rows)} earlier configurations", flush=True)
    ep = sets["validation"]
    for n_res, ridge, training, gq in itertools.product(SELECT_SIZES, ridges, SELECT_TRAINING, SELECT_GAINS):
        m = VisuomotorCESN(dev, cfg.SEED, n=n_res, gain_q=gq)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.fit(sets["train"], ridge=ridge, training=training)
        torch.cuda.synchronize()
        row = dict(n=n_res, ridge=ridge, training=training, gain_q=gq, fit_seconds=time.perf_counter() - t0,
                   trainable_params=m.trainable_parameters())
        with torch.no_grad():
            row.update(modality_errors(m.run(ctx(m, ep, ep["label"], ep["xyn"]), T_EP), ep, info))
        goals = []
        for obs_name, mods in OBS.items():
            res = I.METHODS[INV_METHOD](m, ep, space, (N_ID, N_CTX), mods, iters=INV_ITERS)
            for n in (N_ID, N_CTX):
                r, _ = C.summarise(ep, space, n, *res["est"][n])
                row[f"{obs_name}_acc_{n}"], row[f"{obs_name}_goal_mm_{n}"] = r["acc"], r["goal_err_mm"]
            goals.append(row[f"{obs_name}_goal_mm_{N_CTX}"])
        row["goal_mm_mean3"] = float(np.mean(goals))
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()
               if k in ("n", "ridge", "training", "gain_q", "fit_seconds", "joint_deg", "z_nrmse", "goal_mm_mean3")
               or k.endswith(f"goal_mm_{N_CTX}")}, flush=True)
    g_best = min(r["goal_mm_mean3"] for r in rows)
    d_best = min(r["joint_deg"] for r in rows)
    cand = [r for r in rows if r["goal_mm_mean3"] <= g_best + TOL_MM and r["joint_deg"] <= d_best + TOL_DEG]
    if cand:
        pick = min(cand, key=lambda r: (r["n"], SELECT_TRAINING.index(r["training"]), r["goal_mm_mean3"]))
        how = "within both tolerances, cheapest"
    else:
        pick = min(rows, key=lambda r: r["goal_mm_mean3"] / g_best + r["joint_deg"] / d_best)
        how = "no configuration within both tolerances: lowest relative sum"
    write("select", rows, [k for k in rows[0] if k not in ("n", "ridge", "training", "gain_q")],
          ("n", "ridge", "training", "gain_q"))
    SELECTED.write_text(json.dumps(dict({k: pick[k] for k in ("n", "gain_q", "ridge", "training")}, how=how,
                                        goal_mm_mean3=pick["goal_mm_mean3"], joint_deg=pick["joint_deg"],
                                        best_goal_mm_mean3=g_best, best_joint_deg=d_best,
                                        candidates=len(cand), rule=select.__doc__), indent=2))
    print("selected", {k: pick[k] for k in ("n", "gain_q", "ridge", "training")}, how, flush=True)


# ------------------------------------------------------------------ 0b training-regime selection (validation only)
REGIMES = ("tf", "tf_noise", "no_feedback", "closed_loop", "modality_dropout", "md_closed_loop")  # cheapest first
REGIME_SIZES, REGIME_RIDGES, REGIME_GAINS = (3000,), (3.0, 10.0, 30.0), (1.0, 3.0)
# leak rate: fixed to cfg.LEAK_RATE (0.015, tuned at 20 Hz) at stride 1; at stride k the equivalent per-step leak is
# about 1 - (1 - 0.015)^k (0.059 at k = 4), so it is selected on validation around that value
REGIME_LEAKS = (cfg.LEAK_RATE,) if V.STRIDE == 1 else (0.03, 0.06, 0.12)
TOL_XDEG = 0.5


def select_regimes(sets, info, space, dev):
    """Training regime x ridge x joint gain (3000 neurons, chosen by `select`), on validation only.

    Three scores per configuration: (1) goal error at 30 % averaged over the three observation modes (L-BFGS,
    10 iterations), (2) joint error of autonomous reproduction (true context), (3) cross-modal: joint error when
    the CESN observes the real visual latent during the whole episode and generates the joints (true context).
    Candidates: within TOL_MM, TOL_DEG and TOL_XDEG of the best value of each score; among them the cheapest
    (regimes ordered by fitting cost, REGIMES), ties broken by the goal score. If none meets all three, the lowest
    sum of the three scores relative to their best values. Criterion (3) was added after a quick check showed that
    teacher forcing generates the joints worse when the image is observed than when nothing is (decided by the
    user, 2026-12-07). Also recorded, not in the criterion: joints -> vision latent NRMSE."""
    import itertools
    import json
    rows = []
    ep = sets["validation"]
    T = T_EP
    for n_res, leak, ridge, training, gq in itertools.product(REGIME_SIZES, REGIME_LEAKS, REGIME_RIDGES, REGIMES,
                                                               REGIME_GAINS):
        m = VisuomotorCESN(dev, cfg.SEED, n=n_res, gain_q=gq, leak=leak)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.fit(sets["train"], ridge=ridge, training=training)
        torch.cuda.synchronize()
        row = dict(n=n_res, leak=leak, ridge=ridge, training=training, gain_q=gq, fit_seconds=time.perf_counter() - t0)
        c = ctx(m, ep, ep["label"], ep["xyn"])
        with torch.no_grad():
            row.update(modality_errors(m.run(c, T), ep, info))
            row["xmodal_vision_to_joints_deg"] = modality_errors(m.run(c, T, dict(z=ep["zn"]), n=T), ep, info)["joint_deg"]
            row["xmodal_joints_to_vision_nrmse"] = modality_errors(m.run(c, T, dict(q=ep["qn"]), n=T), ep, info)["z_nrmse"]
        goals = []
        for obs_name, mods in OBS.items():
            res = I.METHODS[INV_METHOD](m, ep, space, (N_ID, N_CTX), mods, iters=INV_ITERS)
            for n in (N_ID, N_CTX):
                r, _ = C.summarise(ep, space, n, *res["est"][n])
                row[f"{obs_name}_acc_{n}"], row[f"{obs_name}_goal_mm_{n}"] = r["acc"], r["goal_err_mm"]
            goals.append(row[f"{obs_name}_goal_mm_{N_CTX}"])
        row["goal_mm_mean3"] = float(np.mean(goals))
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()
               if k in ("leak", "ridge", "training", "gain_q", "fit_seconds", "joint_deg", "xmodal_vision_to_joints_deg",
                        "xmodal_joints_to_vision_nrmse", "goal_mm_mean3")}, flush=True)
    keys = ("goal_mm_mean3", "joint_deg", "xmodal_vision_to_joints_deg")
    tol = dict(zip(keys, (TOL_MM, TOL_DEG, TOL_XDEG)))
    best = {k: min(r[k] for r in rows) for k in keys}
    cand = [r for r in rows if all(r[k] <= best[k] + tol[k] for k in keys)]
    if cand:
        pick = min(cand, key=lambda r: (r["n"], REGIMES.index(r["training"]), r["goal_mm_mean3"]))
        how = "within all three tolerances, cheapest"
    else:
        pick = min(rows, key=lambda r: sum(r[k] / best[k] for k in keys))
        how = "no configuration within all three tolerances: lowest relative sum"
    write("select_regimes", rows, [k for k in rows[0] if k not in ("n", "leak", "ridge", "training", "gain_q")],
          ("n", "leak", "ridge", "training", "gain_q"))
    SELECTED_REGIMES.write_text(json.dumps(dict({k: pick[k] for k in ("n", "leak", "gain_q", "ridge", "training")}, how=how,
                                                scores={k: pick[k] for k in keys}, best=best, candidates=len(cand),
                                                rule=select_regimes.__doc__), indent=2))
    print("selected", {k: pick[k] for k in ("n", "leak", "gain_q", "ridge", "training")}, how, flush=True)


# ------------------------------------------------------------------ size x refit rounds (validation only)
SR_SIZES, SR_ROUNDS = (1500, 2000, 3000), (1, 2, 3)
TOL_IMG_REL = 0.05


def select_size_rounds(sets, info, space, seeds, dev):
    """Reservoir size x refit rounds with the regime chosen by `select_regimes` (modality dropout, ridge, joint gain
    fixed), validation only, mean over the given seeds. Re-done because the size had been chosen by `select` under
    teacher forcing, before the regime changed; the rounds address the cross-modal finding that observing the image
    for the whole episode (stream) gives worse joints than observing 30 % (decided by the user, 2026-12-07).
    Scores (fixed before running): (1) goal error at 30 % averaged over the three observation modes, tolerance
    TOL_MM; (2) forecast joint error (vision + joints observed for 30 %, context inferred, rest generated), TOL_DEG;
    (3) forecast image MSE, within TOL_IMG_REL of the best (relative); (4) cross-modal stream joint error (image
    observed for the whole episode, context inferred from the image at 30 %), TOL_DEG. Candidates: within all four;
    the cheapest (smallest reservoir, then fewest rounds). If none: lowest sum of scores relative to their best.
    Restartable per configuration (select_size_rounds/n<N>_r<R>.csv)."""
    import csv
    import json
    d = OUT / "select_size_rounds"
    d.mkdir(parents=True, exist_ok=True)
    base = json.loads(SELECTED_REGIMES.read_text())
    ep, T, n = sets["validation"], T_EP, N_CTX
    scorer = ImageScorer(info, dev)
    for n_res in SR_SIZES:
        for rounds in SR_ROUNDS:
            path = d / f"n{n_res}_r{rounds}.csv"
            if path.exists():
                continue
            rows = []
            for seed in seeds:
                m = VisuomotorCESN(dev, seed, n=n_res, gain_q=base["gain_q"], leak=base.get("leak", cfg.LEAK_RATE))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.fit(sets["train"], ridge=base["ridge"], training=base["training"], rounds=rounds)
                torch.cuda.synchronize()
                row = dict(n=n_res, rounds=rounds, seed=seed, fit_seconds=time.perf_counter() - t0)
                goals, est = [], {}
                for obs_name, mods in OBS.items():
                    e = I.lbfgs(m, ep, space, (n,), mods, iters=INV_ITERS)["est"][n]
                    est[obs_name] = e
                    r, _ = C.summarise(ep, space, n, *e)
                    row[f"{obs_name}_goal_mm"] = r["goal_err_mm"]
                    goals.append(r["goal_err_mm"])
                row["goal_mm_mean3"] = float(np.mean(goals))
                with torch.no_grad():
                    lab, g = est["vision+joints"]
                    pred = m.run(ctx(m, ep, lab, space.to_n(g).float()), T, _obs_dict(ep, ("z", "q")), n=n)
                    e = modality_errors(pred, ep, info, t0=n)
                    row.update(forecast_joint_deg=e["joint_deg"], forecast_z_nrmse=e["z_nrmse"],
                               forecast_close_err_steps=e["close_err_steps"])
                    row["forecast_image_mse_e3"] = scorer(pred, ep, "validation", n)["image_mse_e3"]
                    lab, g = est["vision"]
                    c = ctx(m, ep, lab, space.to_n(g).float())
                    for mode, k in (("prefix", n), ("stream", T)):
                        row[f"xmodal_{mode}_joint_deg"] = modality_errors(m.run(c, T, dict(z=ep["zn"]), n=k), ep, info)["joint_deg"]
                rows.append(row)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            cesn.csv_write(path, rows)
    rows = []
    for p in sorted(d.glob("n*_r*.csv")):
        with open(p) as f:
            rows += [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    keys = [k for k in rows[0] if k not in ("n", "rounds", "seed")]
    means = mean_rows(rows, keys, ("n", "rounds"))
    cesn.csv_write(d / "rows.csv", rows)
    cesn.csv_write(d / "mean.csv", means)
    sk = ("goal_mm_mean3", "forecast_joint_deg", "forecast_image_mse_e3", "xmodal_stream_joint_deg")
    best = {k: min(r[k] for r in means) for k in sk}
    tol = dict(zip(sk, (TOL_MM, TOL_DEG, TOL_IMG_REL * best["forecast_image_mse_e3"], TOL_DEG)))
    cand = [r for r in means if all(r[k] <= best[k] + tol[k] for k in sk)]
    if cand:
        pick, how = min(cand, key=lambda r: (r["n"], r["rounds"])), "within all four tolerances, cheapest"
    else:
        pick = min(means, key=lambda r: sum(r[k] / best[k] for k in sk))
        how = "no configuration within all four tolerances: lowest relative sum"
    out = dict(n=int(pick["n"]), rounds=int(pick["rounds"]), gain_q=base["gain_q"], ridge=base["ridge"],
               leak=base.get("leak", cfg.LEAK_RATE),
               training=base["training"], how=how, scores={k: pick[k] for k in sk}, best=best, tolerances=tol,
               candidates=len(cand), seeds=list(seeds), rule=select_size_rounds.__doc__)
    SELECTED_SIZE.write_text(json.dumps(out, indent=2))
    print("selected", {k: out[k] for k in ("n", "rounds")}, how, flush=True)


# ------------------------------------------------------------------ 5 efficiency
@torch.no_grad()
def ae_cost(dev):
    """Cost of the (frozen) autoencoder, separate from the CESN: parameters, training time, encode / decode time."""
    import h5py
    from CLEAVER_OPTIMIZED import data as D
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    import json
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    ae.eval()
    S = getattr(ae, "image_size", 256)
    summ = json.loads((C.AE / "training_summary.json").read_text())
    with h5py.File(V.SOURCES["validation"], "r") as f:
        rgb = f[sorted(f.keys())[0]]["rgb"][()]
    ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda", S)
    frames = D.to_tensor(V.raw_frames(rgb), "cuda", S)
    ref256 = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")

    def timed(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0) / reps

    zs = ae.encode_static(ref)
    zd = ae.encode_dynamic(frames[:1] - ref)
    out = dict(ae_run=C.AE_RUN, image_size=S, ae_parameters=int(summ["parameters"]),
               ae_epochs=len(summ["history"]), ae_best_epoch=summ["best_epoch"],
               ae_train_seconds=float(sum(h["seconds"] for h in summ["history"])),
               encode_static_ms=timed(lambda: ae.encode_static(ref)),
               encode_dynamic_ms_per_frame_online=timed(lambda: ae.encode_dynamic(frames[:1] - ref)),
               decode_ms_per_frame_online=timed(lambda: ae.decode(ref256, zd, zs)),
               encode_dynamic_ms_per_frame_batch=timed(lambda: ae.encode_dynamic(frames - ref)) / len(frames),
               gpu=torch.cuda.get_device_name())
    return out


def efficiency(sets, info, space, sizes, dev, seeds=(cfg.SEED,)):
    import json
    rows = []
    ep = sets["validation"]
    for seed in seeds:
        for n_res in sizes:
            hp = chosen() | dict(n=n_res)
            fit = {k: hp.pop(k) for k in FIT_KEYS}
            m = VisuomotorCESN(dev, seed, **hp)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            m.fit(sets["train"], **fit)
            torch.cuda.synchronize()
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            I.fit_inverse(m, sets["train"], sets["validation"])
            torch.cuda.synchronize()
            inverse_fit_s = time.perf_counter() - t1
            with torch.no_grad():
                c1 = m.context(torch.as_tensor(ep["label"][:1], device=dev), ep["static_n"][:1], ep["xyn"][:1])
                m.run(c1, 10)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.run(c1, T_EP)
                torch.cuda.synchronize()
                step_ms = 1e3 * (time.perf_counter() - t0) / T_EP
                pred = m.run(ctx(m, ep, ep["label"], ep["xyn"]), T_EP)
            e = modality_errors(pred, ep, info)
            inv = invert(m, ep, space, (N_OP,), ("z", "q"))
            r, _ = C.summarise(ep, space, N_OP, *inv["est"][N_OP])
            rows.append(dict(seed=seed, reservoir=n_res, trainable_params=m.trainable_parameters(), fit_seconds=fit_s,
                             inverse_fit_seconds=inverse_fit_s,
                             generation_ms_per_step=step_ms, **e, inv_acc=r["acc"], inv_goal_err_mm=r["goal_err_mm"],
                             inv_seconds_per_episode=inv["seconds"] / len(ep["keys"])))
            print(rows[-1], flush=True)
    write("efficiency", rows, [k for k in rows[0] if k not in ("reservoir", "seed")], ("reservoir",))
    cost = ae_cost(dev)
    (OUT / "efficiency" / "ae_cost.json").write_text(json.dumps(cost, indent=2))
    print("AE cost", cost, flush=True)


# ------------------------------------------------------------------ application: pain / no-pain
APP_NS = tuple(sorted({S(n) for n in (1, 2, 3, 5, 10, 15, 23, 45, 67)}))
APP_TAUS = (0.02, 0.05, 0.1, 0.2, 0.3)
# stop-rule check interval: every 5 full-rate steps (4 Hz camera), i.e. every step at stride >= 4
CHECK_EVERY = max(1, round(cfg.OBS_EVERY / V.STRIDE))
# prefix lengths evaluated by the L-BFGS profile: the stop-rule checks (n = 1, 1 + CHECK_EVERY, ...) and APP_NS
APP_PROFILE_NS = sorted(set(range(1, T_EP + 1, CHECK_EVERY)) | set(APP_NS))


def stop_rule(L, ep):
    """The vision paper's stop rule (G.stop_rule) at the current stride: PAIN score > tau on DETECT_CONSECUTIVE
    consecutive checks every CHECK_EVERY steps. Alarm, contact and lead in steps of the current stride."""
    steps = np.arange(0, T_EP, CHECK_EVERY)
    score = (L[:, steps, 0] - L[:, steps, 1]) / (L[:, steps].sum(2) + 1e-12)
    alarms = [G.first_alarm(sc > cfg.DETECT_TAU, steps) for sc in score]
    lab, contact = ep["label"], ep["contact"]
    pain, safe = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    lead = [int(contact[i]) - alarms[i] for i in pain if alarms[i] is not None and alarms[i] < contact[i]]
    first = [alarms[i] for i in pain if alarms[i] is not None]
    return dict(stopped_pct=100 * len(lead) / max(len(pain), 1),
                false_stop_pct=100 * float(np.mean([alarms[i] is not None for i in safe])),
                median_alarm=float(np.median(first)) if first else None,
                median_lead=float(np.median(lead)) if lead else None, min_lead=int(min(lead)) if lead else None,
                step0_above_tau_pct=100 * float(np.mean(score[:, 0] > cfg.DETECT_TAU)))


@torch.no_grad()
def label_profile(model, ep, space, modalities, every=1, chunk=3000):
    """[B, T, 2]: for every prefix length n = 1..T (index n-1) and each outcome, the inversion loss (prefix_loss) at
    the best goal of the exhaustive grid. One rollout per candidate gives all prefix lengths at once."""
    cand_n = space.to_n(space.grid_m(I.GRID_STEP))
    P, B, T = len(cand_n), len(ep["keys"]), T_EP
    b, lab = C.rows(ep, P)
    goals = cand_n.repeat(2 * B, 1)
    L = torch.empty(len(b), T, device=goals.device)
    steps = torch.arange(T, device=goals.device)
    for s in range(0, len(b), chunk):
        sl = slice(s, s + chunk)
        c = model.context(lab[sl], ep["static_n"][b[sl]], goals[sl])
        obs = I._obs(ep, modalities, b[sl])
        pred = model.run(c, T, obs, n=T, every=every)
        total = 0
        for m in obs:
            seen = (steps % interval(every, m) == 0).float()
            p = pred[..., :NZ] if m == "z" else pred[..., NZ:]
            e = (p - obs[m][:, :T]).square().mean(2)
            total = total + (e * seen).cumsum(1) / seen.cumsum(0).clamp(min=1)
        L[sl] = total / len(obs)
    return L.view(B, 2, P, T).amin(2).transpose(1, 2)


def label_profile_lbfgs(model, ep, space, modalities, ns, every=1, batch=64):
    """Like label_profile, but the best goal of each label is found by L-BFGS (INV_BUDGET, 3x3 starts) separately
    for every prefix length in ns. Returns [B, T, 2] with NaN at prefix lengths not in ns."""
    B, T = len(ep["keys"]), T_EP
    out = np.full((B, T, 2), np.nan)
    for s0 in range(0, B, batch):
        idx = np.arange(s0, min(B, s0 + batch))
        sub = {k: (v[idx] if (torch.is_tensor(v) or isinstance(v, np.ndarray)) and len(v) == B else
                   ([v[i] for i in idx] if isinstance(v, list) and len(v) == B else v)) for k, v in ep.items()}
        for n in ns:
            x0 = C.starts(space, sub, I.PER_AXIS)
            L, _, _ = I._lbfgs(model, sub, space, modalities, n, every, x0, INV_BUDGET["lbfgs"]["iters"])
            out[idx, n - 1] = L.amin(2).detach().cpu().numpy()
    return out


def application(sets, info, space, seeds, dev, method="grid"):
    """Pain / no-pain as an application of context inversion (exhaustive grid, the reference method; L-BFGS gives the
    same accuracy). Per prefix length: accuracy and confusion matrix (PAIN = positive). Early-cue check: accuracy
    with 1-5 observed steps (at n = 1 the score uses only the first prediction, made before any observation is fed
    back). Stop rule of the vision paper (PAIN score > tau on 2 consecutive camera checks every 5 steps); tau is
    chosen on validation by: most PAIN episodes stopped before contact, then fewest false stops, then earliest
    median alarm; 0.1 (vision paper) also reported."""
    import json
    rows, stops = [], []
    for seed in seeds:
        m = build(seed, dev, sets)
        for name in SETS:
            ep = sets[name]
            lab = ep["label"]
            for obs_name, mods in OBS.items():
                if method == "joint":
                    # main inversion at every check: PAIN score = 2 alpha - 1 (stored as a pseudo-profile so that
                    # stop_rule's (L_SAFE - L_PAIN) / (L_SAFE + L_PAIN) equals 2 alpha - 1 and argmin gives the label)
                    res = invert(m, ep, space, APP_PROFILE_NS, mods)
                    L = np.full((len(lab), T_EP, 2), np.nan)
                    for n in APP_PROFILE_NS:
                        a_ = res["alpha"][n]
                        L[:, n - 1, 0], L[:, n - 1, 1] = a_, 1 - a_
                    Lc = L[:, [n - 1 for n in APP_PROFILE_NS]]
                    bad = np.flatnonzero(~(Lc.argmin(2) == lab[:, None]).all(0))
                    first = APP_PROFILE_NS[bad[-1] + 1] if len(bad) and bad[-1] + 1 < len(APP_PROFILE_NS) else (
                        APP_PROFILE_NS[0] if not len(bad) else float("nan"))
                elif method == "lbfgs":
                    L = label_profile_lbfgs(m, ep, space, mods, APP_PROFILE_NS)
                    Lc = L[:, [n - 1 for n in APP_PROFILE_NS]]
                    bad = np.flatnonzero(~(Lc.argmin(2) == lab[:, None]).all(0))
                    first = APP_PROFILE_NS[bad[-1] + 1] if len(bad) and bad[-1] + 1 < len(APP_PROFILE_NS) else (
                        APP_PROFILE_NS[0] if not len(bad) else float("nan"))
                else:
                    L = label_profile(m, ep, space, mods).cpu().numpy()
                    first = G.first_all_correct(L, lab)
                row = dict(seed=seed, set=name, observed=obs_name, first100=first)
                for n in APP_NS:
                    hat = L[:, n - 1].argmin(1)
                    row[f"acc_n{n}"] = 100 * float(np.mean(hat == lab))
                    if n in (S(10), S(23)):
                        row[f"tp_n{n}"] = int(((hat == 1) & (lab == 1)).sum())
                        row[f"fn_n{n}"] = int(((hat == 0) & (lab == 1)).sum())
                        row[f"fp_n{n}"] = int(((hat == 1) & (lab == 0)).sum())
                        row[f"tn_n{n}"] = int(((hat == 0) & (lab == 0)).sum())
                rows.append(row)
                for tau in APP_TAUS:
                    old = cfg.DETECT_TAU
                    cfg.DETECT_TAU = tau
                    try:
                        st = stop_rule(L, ep)
                    finally:
                        cfg.DETECT_TAU = old
                    stops.append(dict(seed=seed, set=name, observed=obs_name, tau=tau,
                                      contact_median_step=float(np.median(ep["contact"][lab == 1])),
                                      **{k: ("" if v is None else v) for k, v in st.items()}))
                print(row, flush=True)
    folder = "application" if method == "grid" else f"application_{method}"
    write(folder, rows, [k for k in rows[0] if k not in ("seed", "set", "observed")], ("set", "observed"))
    d = OUT / folder
    keys = [k for k in stops[0] if k not in ("seed", "set", "observed", "tau")]
    num = lambda v: float(v) if v != "" else float("nan")  # noqa: E731
    cesn.csv_write(d / "stop_rows.csv", stops)
    cesn.csv_write(d / "stop_mean.csv", mean_rows(stops, keys, ("set", "observed", "tau")))
    # tau chosen on validation, per observed modality
    chosen_tau = {}
    for obs_name in OBS:
        cand = []
        for tau in APP_TAUS:
            v = [r for r in stops if r["set"] == "validation" and r["observed"] == obs_name and r["tau"] == tau]
            med = np.nanmean([num(r["median_alarm"]) for r in v]) if any(r["median_alarm"] != "" for r in v) else np.nan
            cand.append((-np.mean([r["stopped_pct"] for r in v]), np.mean([r["false_stop_pct"] for r in v]),
                         med if np.isfinite(med) else 1e9, tau))
        chosen_tau[obs_name] = min(cand)[-1]
    (d / "selected_tau.json").write_text(json.dumps(dict(tau=chosen_tau, rule=application.__doc__), indent=2))
    print("tau chosen on validation", chosen_tau, flush=True)


# ------------------------------------------------------------------ smoke test
def smoke(sets, info, space, dev):
    """Tiny end-to-end check: q-free model equals the vision CESN; every experiment runs on 4 episodes."""
    m = VisuomotorCESN(dev, cfg.SEED, gain_q=0.0)
    ref = C.build("A1_static", dev, cfg.SEED)
    ep = sets["validation"]
    c = m.context(torch.as_tensor(ep["label"][:2], device=dev), ep["static_n"][:2], ep["xyn"][:2])
    x = m.run(c, 30, dict(z=ep["zn"][:2]), n=30, collect=True)[..., 1 + m.C:]
    y = ref.features(c, ep["zn"][:2])[:, :30, 1 + ref.C:]
    print("reservoir states equal to the vision CESN (gain_q = 0):", float((x - y).abs().max()), flush=True)
    small = {k: v for k, v in sets.items()}
    sub = lambda d: {k: (v[:4] if (torch.is_tensor(v) or isinstance(v, (np.ndarray, list))) and len(v) == len(d["keys"]) else v)
                     for k, v in d.items()}  # noqa: E731
    for k in SETS:
        small[k] = sub(sets[k])
    m = build(cfg.SEED, dev, sets)
    for method in I.METHODS:
        for mods in OBS.values():
            res = I.METHODS[method](m, small["validation"], space, (10, 30), mods)
            print("inversion", method, mods, {n: (v[0].tolist(), np.round(v[1] * 1000).tolist()[:2]) for n, v in res["est"].items()},
                  f"{res['seconds']:.1f}s", flush=True)
    with torch.no_grad():
        pred = m.run(ctx(m, small["validation"], small["validation"]["label"], small["validation"]["xyn"]), T_EP)
    print("reproduce", modality_errors(pred, small["validation"], info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["forecast", "optimizers", "select", "select_regimes", "select_size_rounds", "unimodal", "baseline", "tune_baseline", "reproduce", "inversion", "crossmodal", "efficiency", "application", "smoke"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[cfg.SEED])
    ap.add_argument("--methods", nargs="+", default=["grid", "lbfgs", "adam", "joint_center", "inverse", "inverse_joint"],
                    choices=list(I.METHODS))
    ap.add_argument("--sizes", type=int, nargs="+", default=[250, 500, 1000, 1500, 2000, 3000])
    ap.add_argument("--ridges", type=float, nargs="+", default=list(SELECT_RIDGES), help="select: ridge values")
    ap.add_argument("--append", action="store_true", help="select: add to the earlier grid instead of replacing it")
    ap.add_argument("--kinds", nargs="+", default=["cesn", "gru", "lstm"], help="baseline: models")
    ap.add_argument("--folder", default="forecast", help="forecast: output subfolder")
    ap.add_argument("--ns", type=int, nargs="+", help="optimizers: prefix lengths (one prefix = per-prefix cost)")
    ap.add_argument("--profile", default="joint", choices=["grid", "lbfgs", "joint"],
                    help="application: label-profile search (joint = main inversion, score 2 alpha - 1)")
    ap.add_argument("--images", action="store_true", help="also decode generated latents and score the images")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, info, space = V.load(dev)
    print(f"AE {C.AE_RUN} | train {len(sets['train']['keys'])} trajectories | output {OUT}", flush=True)
    if a.experiment == "forecast":
        forecast(sets, info, space, a.seeds, a.images, dev, folder=a.folder)
    elif a.experiment == "optimizers":
        optimizers(sets, info, space, dev, tuple(a.seeds), ns=tuple(a.ns) if a.ns else (N_OP,))
    elif a.experiment == "tune_baseline":
        tune_baseline(sets, info, space, [k for k in a.kinds if k != "cesn"], dev)
    elif a.experiment == "baseline":
        baseline(sets, info, space, a.seeds, a.kinds, dev)
    elif a.experiment == "unimodal":
        unimodal(sets, info, space, a.seeds, dev)
    elif a.experiment == "select_size_rounds":
        select_size_rounds(sets, info, space, a.seeds, dev)
    elif a.experiment == "select_regimes":
        select_regimes(sets, info, space, dev)
    elif a.experiment == "select":
        select(sets, info, space, dev, tuple(a.ridges), a.append)
    elif a.experiment == "reproduce":
        reproduce(sets, info, space, a.seeds, a.images, dev)
    elif a.experiment == "inversion":
        inversion(sets, info, space, a.seeds, a.methods, dev)
    elif a.experiment == "crossmodal":
        crossmodal(sets, info, space, a.seeds, a.images, dev)
    elif a.experiment == "efficiency":
        efficiency(sets, info, space, a.sizes, dev, a.seeds)
    elif a.experiment == "application":
        application(sets, info, space, a.seeds, dev, a.profile)
    else:
        smoke(sets, info, space, dev)


if __name__ == "__main__":
    main()
