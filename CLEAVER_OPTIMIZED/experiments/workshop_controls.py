"""Controls requested by the paper's own limitations (test data are only evaluated;
every model / threshold is the frozen deployment configuration).

A. Initial-scene cue.  Recorded frame 1 (the reference) is captured after the first
   planned action, so SAFE and PAIN references of a pair already differ slightly.
   - static-only probes: can z_static alone predict the label?
   - shared-reference control: both variants of a pair use the SAFE frame-1 image
     as reference (identical z_static, identical perceived XY, z_dynamic re-encoded
     against it). Every method is refitted on the control latents.
B. Stop policies.  The closed-loop replay is pixel-identical to the dataset before
   the stop (replay MAE 0), so the deployed rule (k=5, tau, 2 consecutive) applied
   to dataset latents reproduces the simulator decisions. The same rule
   (2 consecutive PAIN predictions) is applied to the nearest and linear baselines.
D. Camera noise. Test RGB (reference and every frame) receives Gaussian pixel noise
   (sigma in gray levels, fixed seed); perception and encoders see the noisy images.
   Models are fitted on clean training data.
C. Forecast. After observing the first n steps (k=5), the CESN runs autonomously;
   NRMSE of the remaining z_dynamic vs. simple references.

    python -m CLEAVER_OPTIMIZED.experiments.workshop_controls
-> outputs/final/controls/
"""
import json

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.detector import deployment_perception
from CLEAVER_OPTIMIZED.experiments.discrete_inference import history, perceived_xy
from CLEAVER_OPTIMIZED.experiments.final_evaluation import features, nearest_features, ridge

AE = cfg.OUT / "autoencoder" / cfg.AE_RUN
OUT = cfg.OUT / "final" / "controls"
FRAMES = [1, 2, 3, 5, 8, 10, 12, 15, 23, 34, 45, 67, 111]
K = cfg.OBS_EVERY


# ------------------------------------------------------------------ A. shared-reference latents
@torch.no_grad()
def export_shared(model, src_path, dst_path):
    s = cfg.REFERENCE_FRAME
    with h5py.File(src_path, "r") as src, h5py.File(dst_path.with_suffix(".tmp"), "w") as dst:
        dst.attrs["reference_frame"] = s
        dst.attrs["sequence_start"] = s
        dst.attrs["note"] = "reference = SAFE frame 1 of the pair for both variants"
        keys = sorted(k for k in src if k.startswith("trajectory_"))
        safe = {int(src[k].attrs["pair_id"]): k for k in keys if int(src[k].attrs["label"]) == 0}
        for key in keys:
            g = src[key]
            ref = data.to_tensor(src[safe[int(g.attrs["pair_id"])]]["rgb"][s:s + 1], "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                zs = model.encode_static(ref).float()[0].cpu().numpy()
            chunks = []
            for t in range(s, g["rgb"].shape[0], 64):
                y = data.to_tensor(g["rgb"][t:t + 64], "cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    chunks.append(model.encode_dynamic(y - ref).float().cpu().numpy())
            out = dst.create_group(key)
            for n, v in g.attrs.items():
                out.attrs[n] = v
            out.attrs["pain_label"] = int(g.attrs["label"])
            out.attrs["reference_key"] = safe[int(g.attrs["pair_id"])]
            out.create_dataset("z_static", data=zs)
            out.create_dataset("z_dynamic", data=np.concatenate(chunks), compression="gzip")
            out.create_dataset("target_world", data=g["target_world"][()])
            out.create_dataset("contact_impulses", data=g["contact_impulses"][s:])
    dst_path.with_suffix(".tmp").replace(dst_path)


def noisy(rgb, sigma, seed):
    if not sigma:
        return rgb
    n = np.random.default_rng(seed).normal(0, sigma, rgb.shape)
    return np.clip(rgb.astype(np.float32) + n, 0, 255).astype(np.uint8)


@torch.no_grad()
def export_noisy(model, src_path, dst_path, pairs, sigma, perception):
    """Test pairs only, own (noisy) reference; also stores perceived goal from the noisy reference."""
    s = cfg.REFERENCE_FRAME
    with h5py.File(src_path, "r") as src, h5py.File(dst_path.with_suffix(".tmp"), "w") as dst:
        dst.attrs["reference_frame"] = s
        dst.attrs["sequence_start"] = s
        dst.attrs["sigma"] = sigma
        for key in sorted(k for k in src if k.startswith("trajectory_")):
            g = src[key]
            if int(g.attrs["pair_id"]) not in pairs:
                continue
            tid = int(key.split("_")[1])
            rgb = np.stack([noisy(g["rgb"][t], sigma, (cfg.SEED, tid, t)) for t in range(s, g["rgb"].shape[0])])
            ref = data.to_tensor(rgb[:1], "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                zs = model.encode_static(ref).float()[0].cpu().numpy()
                zd = torch.cat([model.encode_dynamic(data.to_tensor(rgb[t:t + 64], "cuda") - ref).float()
                                for t in range(0, len(rgb), 64)]).cpu().numpy()
            out = dst.create_group(key)
            for n, v in g.attrs.items():
                out.attrs[n] = v
            out.attrs["pain_label"] = int(g.attrs["label"])
            out.create_dataset("z_static", data=zs)
            out.create_dataset("z_dynamic", data=zd, compression="gzip")
            out.create_dataset("target_world", data=g["target_world"][()])
            out.create_dataset("contact_impulses", data=g["contact_impulses"][s:])
            out.create_dataset("perceived_goal", data=perception.goal_xy(rgb[0])[0])
    dst_path.with_suffix(".tmp").replace(dst_path)


def protocol_data(protocol, grid, offgrid):
    split = cesn.load_latents(grid)
    parts = ["train", "validation"] + (["test"] if protocol == "offgrid" else [])
    pooled = {k: (sum((split[p][k] for p in parts), []) if k == "keys" else np.concatenate([split[p][k] for p in parts]))
              for k in split["train"]}
    test = split["test"] if protocol == "heldout_grid" else cesn.load_latent_set(offgrid)
    if protocol == "noisy":
        with h5py.File(offgrid, "r") as f:
            test["perceived"] = np.stack([f[k]["perceived_goal"][()] for k in test["keys"]])
    return {"train": pooled, "test": test}


def perceived(d, perception, lo, hi, source, shared):
    if "perceived" in d:
        p = torch.as_tensor(d["perceived"], dtype=torch.float32, device=lo.device)
        return 2 * (p - lo) / (hi - lo) - 1, d["perceived"]
    xn, p = perceived_xy(d, perception, lo, hi, source)
    if shared:  # PAIN uses the SAFE reference image of its pair
        idx = {(pp, lab): i for i, (pp, lab) in enumerate(zip(d["pair"], d["label"]))}
        for i, (pp, lab) in enumerate(zip(d["pair"], d["label"])):
            j = idx[pp, 0]
            xn[i], p[i] = xn[j], p[j]
    return xn, p


# ------------------------------------------------------------------ B. stop rule
def first_alarm(votes, steps):
    run = 0
    for t, v in zip(steps, votes):
        run = run + 1 if v else 0
        if run >= cfg.DETECT_CONSECUTIVE:
            return int(t)
    return None


def stop_summary(name, alarms, d):
    lab, contact = d["label"], d["contact"]
    pain, safe = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    lead = [int(contact[i]) - alarms[i] for i in pain if alarms[i] is not None and alarms[i] < contact[i]]
    first = [alarms[i] for i in pain if alarms[i] is not None]
    return dict(method=name, stopped_before_contact_pct=100 * len(lead) / len(pain),
                false_stop_pct=100 * np.mean([alarms[i] is not None for i in safe]),
                median_alarm_step=float(np.median(first)) if first else None,
                median_lead=float(np.median(lead)) if lead else None, min_lead=min(lead) if lead else None)


def run_protocol(protocol, grid, offgrid, shared, dev, extra=None):
    d = protocol_data(protocol, grid, offgrid)
    info, lo, hi = cesn.normalize(d, dev)
    tr, te = d["train"], d["test"]
    model = cesn.build_c161(dev)
    model.fit(tr, cfg.RIDGE)
    perc = deployment_perception("offgrid" if protocol == "offgrid" else "heldout_grid")
    xt, _ = perceived(tr, perc, lo, hi, cfg.RGB, shared)
    xv, _ = perceived(te, perc, lo, hi, cfg.OFFGRID if protocol == "offgrid" else cfg.RGB, shared)
    lab = te["label"]
    tag = dict(protocol=protocol, reference="shared_safe" if shared else "own", **(extra or {}))
    acc = []
    for k in (1, K):
        L = history(model, te, xv, k).cpu().numpy()
        for n in FRAMES:
            W = ridge(features(tr, n, k, xt), tr["label"])
            j = torch.cdist(nearest_features(te, n, k, xv), nearest_features(tr, n, k, xt)).argmin(1).cpu().numpy()
            preds = dict(cesn=L[:, n - 1].argmin(1), nearest=tr["label"][j],
                         linear=(features(te, n, k, xv) @ W > 0).long().cpu().numpy())
            for m, p in preds.items():
                acc.append(dict(**tag, method=m, obs_every=k, frames=n, accuracy_pct=100 * float(np.mean(p == lab))))
    # stop policies at the deployed schedule
    L = history(model, te, xv, K).cpu().numpy()
    steps = np.arange(0, cfg.SEQ_LEN, K)
    score = (L[:, steps, 0] - L[:, steps, 1]) / (L[:, steps].sum(2) + 1e-12)
    stops = [dict(**tag, **stop_summary("cesn_detector", [first_alarm(s > cfg.DETECT_TAU, steps) for s in score], te))]
    stops[0]["step0_score_above_tau_pct"] = 100 * float(np.mean(score[:, 0] > cfg.DETECT_TAU))
    votes = {"nearest": np.zeros((len(lab), len(steps)), bool), "linear": np.zeros((len(lab), len(steps)), bool)}
    Rn = {}
    for s_i, t in enumerate(steps):
        n = t + 1
        W = ridge(features(tr, n, K, xt), tr["label"])
        votes["linear"][:, s_i] = (features(te, n, K, xv) @ W > 0).cpu().numpy()
        j = torch.cdist(nearest_features(te, n, K, xv), nearest_features(tr, n, K, xt)).argmin(1).cpu().numpy()
        votes["nearest"][:, s_i] = tr["label"][j] == 1
    for m, v in votes.items():
        stops.append(dict(**tag, **stop_summary(f"{m}_rule", [first_alarm(row, steps) for row in v], te)))
    alarms_cesn = [first_alarm(s > cfg.DETECT_TAU, steps) for s in score]
    return model, d, xt, xv, acc, stops, alarms_cesn


# ------------------------------------------------------------------ C. forecast
@torch.no_grad()
def forecast(model, d, xt, xv, dev):
    tr, te = d["train"], d["test"]
    y_tr, y = tr["yn"].cpu().numpy(), te["yn"].cpu().numpy()
    rows = []
    L = history(model, te, xv, K).cpu().numpy()
    for n in (23, 45, 111):
        hyp = L[:, n - 1].argmin(1)
        out = {}
        for name, labels in (("cesn (inferred context)", hyp), ("cesn (wrong context)", 1 - te["label"])):
            c = model.context(torch.as_tensor(labels, device=dev), te["static_n"], xv)
            out[name] = model.predict(c, cfg.SEQ_LEN, te["yn"][:, :n], K).cpu().numpy()
        out["label mean"] = np.stack([y_tr[tr["label"] == h].mean(0) for h in hyp])
        nn = []
        for i in range(len(hyp)):
            cand = np.flatnonzero(tr["label"] == hyp[i])
            a = torch.cat([tr["static_n"][cand] / 128 ** .5, xt[cand] / 2 ** .5], 1)
            b = torch.cat([te["static_n"][i:i + 1] / 128 ** .5, xv[i:i + 1] / 2 ** .5], 1)
            nn.append(y_tr[cand[int(torch.cdist(b, a).argmin())]])
        out["nearest scene (same label)"] = np.stack(nn)
        last = (n - 1) // K * K
        out["hold last observation"] = np.repeat(y[:, last:last + 1], cfg.SEQ_LEN, 1)
        for name, p in out.items():
            e = (p[:, n:] - y[:, n:]) ** 2
            rows.append(dict(observed_steps=n, method=name, nrmse_future=float(np.sqrt(e.mean())),
                             nrmse_next_45=float(np.sqrt(e[:, :45].mean())),
                             nrmse_pain=float(np.sqrt(e[te["label"] == 1].mean())),
                             nrmse_safe=float(np.sqrt(e[te["label"] == 0].mean()))))
    np.savez_compressed(OUT / "forecast_example.npz", y=y, keys=np.array(te["keys"]), label=te["label"],
                        pred=out["cesn (inferred context)"], n=111)
    return rows


def static_probe(d, dev):
    tr, te = d["train"], d["test"]
    s_tr, s_te = tr["static_n"], te["static_n"]
    A = torch.cat([s_tr, torch.ones_like(s_tr[:, :1])], 1)
    W = ridge(A, tr["label"])
    lin = (torch.cat([s_te, torch.ones_like(s_te[:, :1])], 1) @ W > 0).long().cpu().numpy()
    near = tr["label"][torch.cdist(s_te, s_tr).argmin(1).cpu().numpy()]
    S = te["static"]
    idx = {(p, l): i for i, (p, l) in enumerate(zip(te["pair"], te["label"]))}
    within = [np.linalg.norm(S[idx[p, 0]] - S[idx[p, 1]]) for p in sorted(set(te["pair"]))]
    D = np.linalg.norm(S[:, None] - S[None], axis=-1)
    other = D[te["pair"][:, None] != te["pair"][None]]
    return dict(linear_static_only_pct=100 * float(np.mean(lin == te["label"])),
                nearest_static_only_pct=100 * float(np.mean(near == te["label"])),
                within_pair_distance_median=float(np.median(within)),
                between_pair_distance_median=float(np.median(other)),
                within_pair_distance_max=float(np.max(within)),
                between_pair_distance_min=float(np.min(other)))


def main():
    dev = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    files = {False: (AE / "latents.h5", AE / "latents_offgrid.h5"),
             True: (AE / "latents_sharedref.h5", AE / "latents_offgrid_sharedref.h5")}
    if not all(p.exists() for p in files[True]):
        ae, _ = load_checkpoint(AE / "autoencoder.pt", "cuda")
        ae.eval()
        export_shared(ae, cfg.RGB, files[True][0])
        export_shared(ae, cfg.OFFGRID, files[True][1])
        del ae
    acc, stops, probes, fc = [], [], [], []
    sim = {}
    for protocol, sim_dir in (("heldout_grid", "sim_closed_loop"), ("offgrid", "sim_closed_loop_offgrid")):
        import csv
        sim[protocol] = {int(r["pair"]) * 2 + int(r["label"]): (int(r["alarm_frame"]) - cfg.REFERENCE_FRAME if r["alarm_frame"] else None)
                         for r in csv.DictReader(open(cfg.OUT / sim_dir / "per_trajectory.csv"))}
        for shared in (False, True):
            model, d, xt, xv, a, s, alarms = run_protocol(protocol, *files[shared], shared, dev)
            acc += a
            stops += s
            probes.append(dict(protocol=protocol, reference="shared_safe" if shared else "own", **static_probe(d, dev)))
            if not shared:  # replay must reproduce the simulator decisions exactly
                te = d["test"]
                keyid = [int(k.split("_")[1]) for k in te["keys"]]
                same = [sim[protocol].get(k) == a_ for k, a_ in zip(keyid, alarms)]
                s[0]["matches_simulator_pct"] = 100 * float(np.mean(same))
                if protocol == "heldout_grid":
                    fc = forecast(model, d, xt, xv, dev)
            print(protocol, "shared" if shared else "own", json.dumps(s, default=str), flush=True)
    # D. camera noise (held-out grid, own reference, frozen detector)
    nacc, nstop = [], []
    perc = deployment_perception("heldout_grid")
    ae = None
    for sigma in (0, 2, 5, 10):
        f = AE / f"latents_test_noise{sigma}.h5"
        if not f.exists():
            if ae is None:
                ae, _ = load_checkpoint(AE / "autoencoder.pt", "cuda")
                ae.eval()
            export_noisy(ae, cfg.RGB, f, set(cfg.TEST), sigma, perc)
        _, _, _, _, a, s, _ = run_protocol("noisy", files[False][0], f, False, dev, dict(sigma=sigma))
        nacc += a
        nstop += s
        print("noise", sigma, json.dumps(s, default=str), flush=True)
    cesn.csv_write(OUT / "noise_accuracy.csv", nacc)
    cesn.csv_write(OUT / "noise_stop_policies.csv", nstop)
    cesn.csv_write(OUT / "accuracy.csv", acc)
    cesn.csv_write(OUT / "stop_policies.csv", stops)
    cesn.csv_write(OUT / "static_probe.csv", probes)
    cesn.csv_write(OUT / "forecast.csv", fc)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
