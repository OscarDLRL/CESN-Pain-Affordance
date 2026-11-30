"""Is the CESN's pain prediction genuine? Four experiments, nothing tuned (deployed configuration C161).

  seeds          (E4) five reservoir seeds x {held-out grid, off-grid, 7-fold leave-one-location-out CV}:
                 first prefix with 100 % accuracy, deployed stop rule, forecast NRMSE.
  counterfactual (E1+E2) generate the action that would have caused pain: for every SAFE test trajectory the
                 CESN runs under the PAIN context from the SAFE start (n_obs observed steps) and is compared with
                 the PAIN trajectory of the same pair (same start, same goal). Symmetrically PAIN -> SAFE.
                 References: nearest training trajectory of the target label by scene (s, g_p) ("retrieval"),
                 the same-start training trajectory at the nearest grid position, the label mean.
                 Spatial specificity (E2): is the generated action closer to the true one at the NEW position than
                 to the same-start action at any fitting position? Plus arm-silhouette IoU of decoded frames.
  distance       (E3) leave-one-location-out over all 9 grid positions (fit on 8) and the 4 off-grid positions
                 (fit on 9): every metric per held-out position vs its distance to the nearest fitting position.

    python -m CLEAVER_OPTIMIZED.experiments.genuine_generalisation seeds counterfactual distance
-> outputs/final/genuine/
"""
import argparse
import json
import time

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments.discrete_inference import history
from CLEAVER_OPTIMIZED.perception import apply_h, collect, fit_h, template_from

AE = cfg.OUT / "autoencoder" / cfg.AE_RUN
OUT = cfg.OUT / "final" / "genuine"
K = cfg.OBS_EVERY
SEEDS = [42, 1, 2, 3, 4]
AE_TRAIN_OBJECTS = None  # filled from the split: objects whose pairs are in TRAIN (the AE saw their images)


# ------------------------------------------------------------------ data
def attrs(path, keys):
    """object id and a robot-start id shared by both datasets (from the requested start position, mm)."""
    with h5py.File(path, "r") as f:
        obj = np.array([int(f[k].attrs["object_id"]) for k in keys])
        start = np.array([hash(tuple(np.round(f[k]["requested_start_xyz"][()] * 1000).astype(int))) for k in keys])
    return obj, start


def grid_pool():
    s = cesn.load_latents(AE / "latents.h5")
    pool = {k: (sum((s[p][k] for p in s), []) if k == "keys" else np.concatenate([s[p][k] for p in s])) for k in s["train"]}
    pool["object"], pool["start"] = attrs(cfg.RGB, pool["keys"])
    pool["source"] = np.array(["grid"] * len(pool["keys"]))
    return pool


def offgrid_set():
    d = cesn.load_latent_set(AE / "latents_offgrid.h5")
    d["object"], d["start"] = attrs(cfg.OFFGRID, d["keys"])
    d["source"] = np.array(["offgrid"] * len(d["keys"]))
    return d


def take(d, mask):
    idx = np.flatnonzero(mask)
    return {k: ([v[i] for i in idx] if k == "keys" else v[idx]) for k, v in d.items()}


_PX = {}


def reference_px(path, keys, tmpl_key):
    """Knife pixel in every reference image, with the template cut from tmpl_key (cached)."""
    if (path, tmpl_key) not in _PX:
        with h5py.File(cfg.RGB, "r") as f:
            tmpl = template_from(f[tmpl_key]["rgb"][0], f[tmpl_key]["rgb"][cfg.REFERENCE_FRAME])
        _PX[path, tmpl_key] = {r["key"]: (r["px"], r["goal"]) for r in collect(path, tmpl)}
    return _PX[path, tmpl_key]


def fold(fit, test, test_path, dev, fit_path=cfg.RGB):
    """Normalise on `fit`, fit the perception homography on `fit` (template from a fitting trajectory),
    perceived goals for both. Returns (d, xt, xv, perception error mm, lo, hi, info)."""
    d = {"train": fit, "test": test}
    info, lo, hi = cesn.normalize(d, dev)
    tmpl_key = fit["keys"][0]
    grid_px = reference_px(fit_path, None, tmpl_key)
    H = fit_h([dict(px=grid_px[k][0], goal=grid_px[k][1]) for k in fit["keys"]])
    test_px = reference_px(test_path, None, tmpl_key)

    def perceived(keys, table):
        p = apply_h(H, np.stack([table[k][0] for k in keys]))
        t = torch.as_tensor(p, dtype=torch.float32, device=dev)
        return 2 * (t - lo) / (hi - lo) - 1, p

    xt, _ = perceived(fit["keys"], grid_px)
    xv, p = perceived(test["keys"], test_px)
    err = np.linalg.norm(p - test["xy"], axis=1) * 1000
    return d, xt, xv, err, info


# ------------------------------------------------------------------ metrics
def first_all_correct(L, label):
    """First prefix length n from which every trajectory is classified correctly at every later n."""
    ok = (L.argmin(2) == label[:, None]).all(0)
    bad = np.flatnonzero(~ok)
    return int(bad[-1] + 2) if len(bad) else 1


def first_alarm(votes, steps):
    run = 0
    for t, v in zip(steps, votes):
        run = run + 1 if v else 0
        if run >= cfg.DETECT_CONSECUTIVE:
            return int(t)
    return None


def stop_rule(L5, te):
    steps = np.arange(0, cfg.SEQ_LEN, K)
    score = (L5[:, steps, 0] - L5[:, steps, 1]) / (L5[:, steps].sum(2) + 1e-12)
    alarms = [first_alarm(s > cfg.DETECT_TAU, steps) for s in score]
    lab, contact = te["label"], te["contact"]
    pain, safe = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    lead = [int(contact[i]) - alarms[i] for i in pain if alarms[i] is not None and alarms[i] < contact[i]]
    first = [alarms[i] for i in pain if alarms[i] is not None]
    return dict(stopped_pct=100 * len(lead) / max(len(pain), 1), false_stop_pct=100 * float(np.mean([alarms[i] is not None for i in safe])),
                median_alarm=float(np.median(first)) if first else None, median_lead=float(np.median(lead)) if lead else None,
                min_lead=int(min(lead)) if lead else None, step0_above_tau_pct=100 * float(np.mean(score[:, 0] > cfg.DETECT_TAU)))


def nrmse(p, y):
    return float(np.sqrt(((p - y) ** 2).mean()))


@torch.no_grad()
def classify_and_stop(model, d, xv):
    te = d["test"]
    L1 = history(model, te, xv, 1).cpu().numpy()
    L5 = history(model, te, xv, K).cpu().numpy()
    lab = te["label"]
    row = dict(first100_k1=first_all_correct(L1, lab), first100_k5=first_all_correct(L5, lab))
    for n in (1, 5, 10, 15, 23, 45):
        row[f"acc_k5_n{n}"] = 100 * float(np.mean(L5[:, n - 1].argmin(1) == lab))
    row.update(stop_rule(L5, te))
    return row, L5


@torch.no_grad()
def forecast(model, d, xt, xv, L5, dev, ns=(23, 45, 111)):
    tr, te = d["train"], d["test"]
    y_tr, y = tr["yn"].cpu().numpy(), te["yn"].cpu().numpy()
    row = {}
    for n in ns:
        hyp = L5[:, n - 1].argmin(1)
        for name, labels in (("inferred", hyp), ("wrong", 1 - te["label"])):
            c = model.context(torch.as_tensor(labels, device=dev), te["static_n"], xv)
            p = model.predict(c, cfg.SEQ_LEN, te["yn"][:, :n], K).cpu().numpy()
            row[f"fc_{name}_n{n}"] = nrmse(p[:, n:], y[:, n:])
            if name == "inferred":
                row[f"fc_inferred_pain_n{n}"] = nrmse(p[te["label"] == 1, n:], y[te["label"] == 1, n:])
        nn = retrieve_scene(tr, xt, te, xv, hyp)
        row[f"fc_scene_n{n}"] = nrmse(y_tr[nn][:, n:], y[:, n:])
    return row


def retrieve_scene(tr, xt, te, xv, labels):
    """Index of the fitting trajectory with the given label whose scene (s, g_p) is closest."""
    out = []
    for i, lab in enumerate(labels):
        cand = np.flatnonzero(tr["label"] == lab)
        a = torch.cat([tr["static_n"][cand] / 128 ** .5, xt[cand] / 2 ** .5], 1)
        b = torch.cat([te["static_n"][i:i + 1] / 128 ** .5, xv[i:i + 1] / 2 ** .5], 1)
        out.append(cand[int(torch.cdist(b, a).argmin())])
    return np.array(out)


def retrieve_same_start(tr, te, labels):
    """Fitting trajectory with the given label, the same robot start and the nearest object position (None if no start match)."""
    out = []
    for i, lab in enumerate(labels):
        cand = np.flatnonzero((tr["label"] == lab) & (tr["start"] == te["start"][i]))
        if not len(cand):
            out.append(-1)
            continue
        out.append(cand[np.argmin(np.linalg.norm(tr["xy"][cand] - te["xy"][i], axis=1))])
    return np.array(out)


WINDOWS = {"all": slice(0, cfg.SEQ_LEN), "reach": slice(0, 111), "grasp_lift": slice(111, cfg.SEQ_LEN)}


@torch.no_grad()
def counterfactual(model, d, xt, xv, dev, n_obs=(0, 1, 5)):
    """Generate the other outcome of every test trajectory and compare with its pair partner."""
    tr, te = d["train"], d["test"]
    y_tr, y = tr["yn"].cpu().numpy(), te["yn"].cpu().numpy()
    partner = np.array([np.flatnonzero((te["pair"] == p) & (te["label"] != l))[0] for p, l in zip(te["pair"], te["label"])])
    target = 1 - te["label"]
    truth = y[partner]
    rows, gens = [], {}
    refs = dict(retrieval_scene=y_tr[retrieve_scene(tr, xt, te, xv, target)],
                label_mean=np.stack([y_tr[tr["label"] == t].mean(0) for t in target]),
                unchanged=y)  # "the other outcome looks like this one"
    ss = retrieve_same_start(tr, te, target)
    if (ss >= 0).all():
        refs["retrieval_same_start"] = y_tr[ss]
    for n in n_obs:
        c = model.context(torch.as_tensor(target, device=dev), te["static_n"], xv)
        g = model.predict(c, cfg.SEQ_LEN, te["yn"][:, :n] if n else None, K).cpu().numpy()
        gens[n] = g
        for direction, m in (("safe_to_pain", te["label"] == 0), ("pain_to_safe", te["label"] == 1)):
            for w, s in WINDOWS.items():
                rows.append(dict(method=f"cesn_n{n}", direction=direction, window=w, nrmse=nrmse(g[m, s], truth[m, s])))
    for name, r in refs.items():
        for direction, m in (("safe_to_pain", te["label"] == 0), ("pain_to_safe", te["label"] == 1)):
            for w, s in WINDOWS.items():
                rows.append(dict(method=name, direction=direction, window=w, nrmse=nrmse(r[m, s], truth[m, s])))
    return rows, gens, partner, refs


@torch.no_grad()
def specificity(gen, d, partner):
    """For SAFE test trajectories: is the generated PAIN action closer to the true PAIN action at the new position
    than to the same-start PAIN action at every fitting position? (grid starts only; latent space, steps 0-140)."""
    tr, te = d["train"], d["test"]
    y_tr, y = tr["yn"].cpu().numpy(), te["yn"].cpu().numpy()
    s = slice(0, 141)
    rows = []
    for i in np.flatnonzero(te["label"] == 0):
        cand = np.flatnonzero((tr["label"] == 1) & (tr["start"] == te["start"][i]))
        if not len(cand):
            continue
        e_true = nrmse(gen[i, s], y[partner[i], s])
        e_fit = np.array([nrmse(gen[i, s], y_tr[j, s]) for j in cand])
        # how far the true PAIN action at the new position is from the fitting-position ones (the gap to bridge)
        gap = np.array([nrmse(y[partner[i], s], y_tr[j, s]) for j in cand])
        rows.append(dict(key=te["keys"][i], start=int(te["start"][i]), closest_is_true=bool(e_true < e_fit.min()),
                         err_true=e_true, err_best_fit_position=float(e_fit.min()), gap_true_to_nearest_fit=float(gap.min())))
    return rows


# ------------------------------------------------------------------ images (E2)
def silhouette(img, ref, thr=0.1):
    return np.abs(img - ref).mean(-1) > thr


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


@torch.no_grad()
def image_check(ae, d, info, gen, partner, refs, test_path, frames=(30, 60, 90, 110, 140, 180, 221), figure=None):
    """Decode generated latents (counterfactual PAIN from SAFE starts) and compare arm silhouettes with the real
    PAIN frames. References: AE reconstruction of the real PAIN latents (upper bound), retrieval (real frames of the
    retrieved fitting trajectory, own reference)."""
    te, tr = d["test"], d["train"]
    zm = np.asarray(info["dynamic_mean"], np.float32)
    zs = float(info["dynamic_scale"])
    dev = torch.device("cuda")
    rows = []
    safe = np.flatnonzero(te["label"] == 0)
    fsrc = h5py.File(test_path, "r")
    fgrid = h5py.File(cfg.RGB, "r")
    pics = None
    for i in safe:
        j = partner[i]
        ref_rgb = fsrc[te["keys"][i]]["rgb"][cfg.REFERENCE_FRAME]
        tgt = fsrc[te["keys"][j]]["rgb"]
        ref = D.to_tensor(ref_rgb[None], dev)
        zst = torch.as_tensor(te["static"][i][None], device=dev)
        fr = np.array(frames)
        zg = torch.as_tensor(gen[i, fr] * zs + zm, device=dev)
        zt = torch.as_tensor(te["z"][j][fr], device=dev)
        zq = torch.as_tensor(refs["retrieval_scene"][i, fr] * zs + zm, device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            img_q = ae.decode(ref.expand(len(fr), -1, -1, -1), zq, zst.expand(len(fr), -1))[0].float()
            img_g = ae.decode(ref.expand(len(fr), -1, -1, -1), zg, zst.expand(len(fr), -1))[0].float()
            img_r = ae.decode(ref.expand(len(fr), -1, -1, -1), zt, zst.expand(len(fr), -1))[0].float()
        img_g = img_g.permute(0, 2, 3, 1).cpu().numpy()
        img_r = img_r.permute(0, 2, 3, 1).cpu().numpy()
        img_q = img_q.permute(0, 2, 3, 1).cpu().numpy()
        r0 = ref_rgb.astype(np.float32) / 255
        real = tgt[cfg.REFERENCE_FRAME + fr].astype(np.float32) / 255
        real0 = tgt[cfg.REFERENCE_FRAME].astype(np.float32) / 255
        rk = refs["retrieval_key"][i]
        rr = fgrid[rk]["rgb"]
        retr_img = rr[cfg.REFERENCE_FRAME + fr].astype(np.float32) / 255
        retr0 = rr[cfg.REFERENCE_FRAME].astype(np.float32) / 255
        for t_i, t in enumerate(fr):
            m_true = silhouette(real[t_i], real0)
            rows.append(dict(key=te["keys"][i], frame=int(t), iou_generated=iou(silhouette(img_g[t_i], r0), m_true),
                             iou_ae_reconstruction=iou(silhouette(img_r[t_i], r0), m_true),
                             iou_retrieval=iou(silhouette(retr_img[t_i], retr0), m_true),
                             iou_retrieval_decoded=iou(silhouette(img_q[t_i], r0), m_true)))
        if figure is not None and pics is None and te["source"][i] == "grid":
            obs = fsrc[te["keys"][i]]["rgb"][cfg.REFERENCE_FRAME + fr]
            pics = dict(key=te["keys"][i], frames=fr, observed=obs, real=(real * 255).astype(np.uint8),
                        generated=(img_g * 255).astype(np.uint8), retrieval=(retr_img * 255).astype(np.uint8), retrieval_key=rk)
    fsrc.close()
    fgrid.close()
    if figure is not None and pics is not None:
        draw(pics, figure)
    return rows


def draw(p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [("observed", "SAFE (observed start)"), ("real", "PAIN real (pair)"), ("generated", "CESN: PAIN generated"),
             ("retrieval", "Retrieval: nearest\ntraining PAIN")]
    n = len(p["frames"])
    fig, ax = plt.subplots(len(names), n, figsize=(1.6 * n, 1.7 * len(names)))
    for r, (k, label) in enumerate(names):
        for c in range(n):
            ax[r, c].imshow(p[k][c])
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(f"step {p['frames'][c]}", fontsize=8)
        ax[r, 0].set_ylabel(label, fontsize=8)
    fig.suptitle(f"Counterfactual PAIN action from a SAFE start, {p['key']} (unseen position); retrieval = {p['retrieval_key']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ experiments
def protocols(grid, off):
    test_objects = sorted(set(grid["object"][np.isin(grid["pair"], cfg.TEST)]))
    held = np.isin(grid["object"], test_objects)
    yield "heldout_grid", take(grid, ~held), take(grid, held), cfg.RGB
    yield "offgrid", grid, off, cfg.OFFGRID


def lolo_folds(grid, objects):
    for o in objects:
        yield o, take(grid, (grid["object"] != o)), take(grid, grid["object"] == o)


def run_seeds(dev):
    grid, off = grid_pool(), offgrid_set()
    fitval = take(grid, ~np.isin(grid["pair"], cfg.TEST))
    cv_objects = sorted(set(fitval["object"]))
    rows = []
    for seed in SEEDS:
        for name, fit, test, path in protocols(grid, off):
            d, xt, xv, perr, info = fold(fit, test, path, dev)
            model = cesn.build_c161(dev, seed)
            model.fit(d["train"], cfg.RIDGE)
            r, L5 = classify_and_stop(model, d, xv)
            r.update(forecast(model, d, xt, xv, L5, dev))
            rows.append(dict(seed=seed, protocol=name, perception_mm=float(perr.mean()), **r))
            print(seed, name, {k: r[k] for k in ("first100_k5", "stopped_pct", "false_stop_pct", "min_lead", "fc_inferred_n23")}, flush=True)
        cv = []
        for o, fit, test in lolo_folds(fitval, cv_objects):
            d, xt, xv, perr, info = fold(fit, test, cfg.RGB, dev)
            model = cesn.build_c161(dev, seed)
            model.fit(d["train"], cfg.RIDGE)
            r, _ = classify_and_stop(model, d, xv)
            cv.append(r)
        rows.append(dict(seed=seed, protocol="lolo_cv7", first100_k5=max(r["first100_k5"] for r in cv),
                         first100_k1=max(r["first100_k1"] for r in cv),
                         stopped_pct=float(np.mean([r["stopped_pct"] for r in cv])),
                         false_stop_pct=float(np.mean([r["false_stop_pct"] for r in cv])),
                         min_lead=min(r["min_lead"] for r in cv if r["min_lead"] is not None),
                         folds_all_stopped=int(sum(r["stopped_pct"] == 100 for r in cv)),
                         folds_no_false=int(sum(r["false_stop_pct"] == 0 for r in cv))))
        print(seed, "lolo_cv7", rows[-1], flush=True)
    out = OUT / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    cesn.csv_write(out / "per_seed.csv", union(rows))
    summary = []
    for proto in ("heldout_grid", "offgrid", "lolo_cv7"):
        rr = [r for r in rows if r["protocol"] == proto]
        s = dict(protocol=proto, seeds=len(rr))
        for k in rr[0]:
            if k in ("seed", "protocol"):
                continue
            v = [r[k] for r in rr if r.get(k) is not None]
            if v and all(isinstance(x, (int, float)) for x in v):
                s[f"{k}_mean"], s[f"{k}_sd"], s[f"{k}_min"], s[f"{k}_max"] = float(np.mean(v)), float(np.std(v)), float(np.min(v)), float(np.max(v))
        summary.append(s)
    cesn.atomic_json(out / "summary.json", summary)


def union(rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    return [{k: r.get(k) for k in keys} for r in rows]


def run_counterfactual(dev):
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    grid, off = grid_pool(), offgrid_set()
    ae, _ = load_checkpoint(AE / "autoencoder.pt", "cuda")
    out = OUT / "counterfactual"
    out.mkdir(parents=True, exist_ok=True)
    rows, spec, imgs = [], [], []
    for name, fit, test, path in protocols(grid, off):
        d, xt, xv, perr, info = fold(fit, test, path, dev)
        model = cesn.build_c161(dev, cfg.SEED)
        model.fit(d["train"], cfg.RIDGE)
        r, gens, partner, refs = counterfactual(model, d, xt, xv, dev)
        rows += [dict(protocol=name, **x) for x in r]
        spec += [dict(protocol=name, n_obs=n, **x) for n in (0, 1) for x in specificity(gens[n], d, partner)]
        refs["retrieval_key"] = [d["train"]["keys"][j] for j in retrieve_scene(d["train"], xt, d["test"], xv, 1 - d["test"]["label"])]
        imgs += [dict(protocol=name, **x) for x in image_check(ae, d, info, gens[1], partner, refs, path,
                                                                 figure=out / "counterfactual_pair.png" if name == "heldout_grid" else None)]
        np.savez_compressed(out / f"generated_{name}.npz", keys=np.array(d["test"]["keys"]), label=d["test"]["label"],
                            partner=partner, gen_n0=gens[0], gen_n1=gens[1], gen_n5=gens[5])
        print(name, "done", flush=True)
    cesn.csv_write(out / "nrmse.csv", rows)
    cesn.csv_write(out / "specificity.csv", spec)
    cesn.csv_write(out / "silhouette_iou.csv", imgs)
    summ = {}
    for name in ("heldout_grid", "offgrid"):
        s = [x for x in spec if x["protocol"] == name]
        summ[name] = dict(
            nrmse={f"{x['method']}|{x['direction']}|{x['window']}": round(x["nrmse"], 4) for x in rows if x["protocol"] == name},
            specificity={f"n{n}": dict(closest_is_true_pct=100 * float(np.mean([x["closest_is_true"] for x in s if x["n_obs"] == n])),
                                       err_true=float(np.mean([x["err_true"] for x in s if x["n_obs"] == n])),
                                       err_best_fit_position=float(np.mean([x["err_best_fit_position"] for x in s if x["n_obs"] == n])),
                                       gap_true_to_nearest_fit=float(np.mean([x["gap_true_to_nearest_fit"] for x in s if x["n_obs"] == n])),
                                       count=len([x for x in s if x["n_obs"] == n])) for n in (0, 1)},
            iou={m: {str(f): float(np.mean([x[m] for x in imgs if x["protocol"] == name and x["frame"] == f]))
                     for f in sorted({x["frame"] for x in imgs})} for m in ("iou_generated", "iou_ae_reconstruction", "iou_retrieval", "iou_retrieval_decoded")})
    cesn.atomic_json(out / "summary.json", summ)


def run_distance(dev, seeds=(42,)):
    grid, off = grid_pool(), offgrid_set()
    pos = {o: grid["xy"][grid["object"] == o][0] for o in sorted(set(grid["object"]))}
    ae_train = sorted(set(grid["object"][np.isin(grid["pair"], cfg.TRAIN)]))
    rows = []
    for seed in seeds:
        jobs = [(f"K{o + 1}", fit, test, cfg.RGB, o) for o, fit, test in lolo_folds(grid, sorted(pos))]
        for o in sorted(set(off["object"])):
            jobs.append((f"OFF{o + 1}", grid, take(off, off["object"] == o), cfg.OFFGRID, None))
        for name, fit, test, path, o in jobs:
            fit_pos = np.stack([pos[q] for q in sorted(set(fit["object"]))])
            xy = test["xy"][0]
            dist = float(np.min(np.linalg.norm(fit_pos - xy, axis=1)) * 100)
            lo, hi = fit_pos.min(0), fit_pos.max(0)
            d, xt, xv, perr, info = fold(fit, test, path, dev)
            model = cesn.build_c161(dev, seed)
            model.fit(d["train"], cfg.RIDGE)
            r, L5 = classify_and_stop(model, d, xv)
            r.update(forecast(model, d, xt, xv, L5, dev, ns=(23,)))
            cf, gens, partner, _ = counterfactual(model, d, xt, xv, dev, n_obs=(1,))
            pick = {f"cf_{x['method']}": x["nrmse"] for x in cf if x["direction"] == "safe_to_pain" and x["window"] == "all"}
            sp = specificity(gens[1], d, partner)
            rows.append(dict(seed=seed, position=name, x_cm=float(xy[0] * 100), y_cm=float(xy[1] * 100), dist_nearest_fit_cm=dist,
                             outside_fit_box=bool(np.any(xy < lo - 1e-6) or np.any(xy > hi + 1e-6)),
                             ae_saw_position=bool(o is not None and o in ae_train), new_robot_starts=bool(name.startswith("OFF")),
                             perception_mm=float(perr.mean()), **r, **pick,
                             specificity_pct=100 * float(np.mean([x["closest_is_true"] for x in sp])) if sp else None,
                             specificity_count=len(sp)))
            print(seed, name, f"dist {dist:.1f} cm", {k: rows[-1][k] for k in ("first100_k5", "stopped_pct", "false_stop_pct", "fc_inferred_n23",
                                                                                "cf_cesn_n1", "cf_retrieval_scene", "specificity_pct")}, flush=True)
    out = OUT / "distance"
    out.mkdir(parents=True, exist_ok=True)
    cesn.csv_write(out / "per_position.csv", union(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["seeds", "counterfactual", "distance", "distance_seeds"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    for w in a.what:
        t0 = time.perf_counter()
        {"seeds": lambda: run_seeds(dev), "counterfactual": lambda: run_counterfactual(dev),
         "distance": lambda: run_distance(dev), "distance_seeds": lambda: run_distance(dev, SEEDS)}[w]()
        print(f"== {w} {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
