"""Does letting the CESN also infer the object XY help generalisation?

Current model: XY is measured on I0 (perception) and fixed; only SAFE/PAIN is inferred.
Hybrid: the CESN runs 2 hypotheses x J candidate positions around the perceived XY, all in parallel and
incrementally (same loss, same schedule k = 5); the outcome loss of a hypothesis is its best loss over the
candidate positions (profile over XY) and the inferred XY is the overall argmin.

Search sets, evaluated on the same run (sub-sets of one candidate grid):
  fixed   offset 0 (the deployed model)
  local   +-10 mm, 5 mm step (25 candidates)
  wide    +-25 mm, 5 mm step (121 candidates)
Conditions (test data never used for fitting; reservoir seeds 42, 1, 2, 3, 4):
  own Panda, held-out grid and off-grid; perception shifted by 0 / 5 / 10 / 20 mm (random direction per episode)
  camera turned 5 / 15 / 30 deg (observed_agent yaw sets, zero-shot): perception degrades on its own
  no perception (seed 42 only): candidates cover the whole fitting workspace at 10 mm
Metrics: accuracy at n = 10 / 15 / 23 / 45 (k = 5), first n with 100 %, deployed stop rule (tau, 2 consecutive),
XY error of perception and of the inferred XY, latency per control step for one episode (2 x J reservoirs).

    python -m CLEAVER_OPTIMIZED.experiments.xy_refinement
-> outputs/final/xy_refinement/{results.csv, summary.csv, latency.csv}
"""
import argparse
import time

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments import genuine_generalisation as G
from CLEAVER_OPTIMIZED.experiments import observed_agent_eval as O

OUT = cfg.OUT / "final" / "xy_refinement"
K = cfg.OBS_EVERY
STEP = 0.005
OFFS = np.arange(-5, 6) * STEP  # +-25 mm
SHIFTS_MM = [0, 5, 10, 20]
NS = [10, 15, 23, 45]


def candidate_grid(radius_steps):
    g = np.arange(-radius_steps, radius_steps + 1) * STEP
    return np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)


@torch.no_grad()
def joint_history(model, te, xy_m, cands, lo, hi, chunk=6000):
    """Loss history [B, T, 2, J] for every (hypothesis, candidate XY), candidates in metres per episode
    (xy_m [B, 2] centre + cands [J, 2] offsets, or cands [B, J, 2] absolute when xy_m is None)."""
    B, T = len(te["keys"]), te["yn"].shape[1]
    if xy_m is None:
        absxy = torch.as_tensor(cands, dtype=torch.float32, device=lo.device)
    else:
        absxy = torch.as_tensor(xy_m, dtype=torch.float32, device=lo.device)[:, None] + \
            torch.as_tensor(cands, dtype=torch.float32, device=lo.device)[None]
    J = absxy.shape[1]
    xyn = 2 * (absxy - lo) / (hi - lo) - 1  # [B, J, 2]
    # rows ordered (b, c, j)
    b_idx = torch.arange(B, device=lo.device).repeat_interleave(2 * J)
    c_idx = torch.arange(2, device=lo.device).repeat_interleave(J).repeat(B)
    j_idx = torch.arange(J, device=lo.device).repeat(2 * B)
    out = torch.empty(B * 2 * J, T, device=lo.device)
    for s in range(0, len(b_idx), chunk):
        b, c, j = b_idx[s:s + chunk], c_idx[s:s + chunk], j_idx[s:s + chunk]
        ctx = model.context(c, te["static_n"][b], xyn[b, j])
        base = ctx @ model.Win + model.bias
        const, qr = model._readout_parts(ctx)
        r = ctx.new_zeros(len(b), model.n)
        prev = ctx.new_zeros(len(b), qr.shape[1])
        sq = ctx.new_zeros(len(b))
        cnt = 0
        for t in range(T):
            r = model._step(base, r, prev)
            y = const + r @ qr
            if t % K == 0:
                z = te["yn"][b, t]
                sq += (y - z).square().mean(1)
                cnt += 1
                prev = z
            else:
                prev = y
            out[s:s + chunk, t] = sq / cnt
    return out.view(B, 2, J, T).permute(0, 3, 1, 2).cpu().numpy(), absxy.cpu().numpy()


def metrics(L, te, absxy, mask):
    """L [B, T, 2, J]; mask selects the candidate subset."""
    Ls = L[..., mask]
    prof = Ls.min(3)  # [B, T, 2]
    lab = te["label"]
    row = {f"acc_n{n}": 100 * float(np.mean(prof[:, n - 1].argmin(1) == lab)) for n in NS}
    sub = prof[:, np.arange(0, cfg.SEQ_LEN, 1)]
    row["first100_k5"] = G.first_all_correct(sub, lab)
    row.update(G.stop_rule(prof, te))
    cand = absxy[:, mask]
    for n in (1, 23, 45):
        flat = Ls[:, n - 1].reshape(len(lab), -1)
        jj = flat.argmin(1) % mask.sum()
        est = cand[np.arange(len(lab)), jj]
        row[f"xy_err_mm_n{n}"] = float(np.mean(np.linalg.norm(est - te["xy"], axis=1)) * 1000)
    return row


@torch.no_grad()
def latency(model, te, lo, hi, J, reps=50):
    """Median ms of one incremental control step (with observation) for ONE episode, 2 x J reservoirs."""
    one = {k: v[:1] for k, v in te.items() if k != "keys"}
    ctx = model.context(torch.arange(2, device=lo.device).repeat_interleave(J), one["static_n"].expand(2 * J, -1),
                        torch.zeros(2 * J, 2, device=lo.device))
    base = ctx @ model.Win + model.bias
    const, qr = model._readout_parts(ctx)
    r, prev, sq = ctx.new_zeros(2 * J, model.n), ctx.new_zeros(2 * J, qr.shape[1]), ctx.new_zeros(2 * J)
    z = one["yn"][0, 0]
    ts = []
    for i in range(reps + 5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = model._step(base, r, prev)
        y = const + r @ qr
        sq += (y - z).square().mean(1)
        prev = z.expand_as(y)
        (sq / 1).view(2, J).min(1)
        torch.cuda.synchronize()
        if i >= 5:
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def run(dev, seeds, out_rows):
    own_g, own_o = O.load("own", "grid"), O.load("own", "offgrid")
    own_fit, own_test = G.take(own_g, ~O.test_mask(own_g)), G.take(own_g, O.test_mask(own_g))
    setups = [("own", "heldout_grid", own_fit, own_test, cfg.RGB),
              ("own", "offgrid", own_g, own_o, cfg.OFFGRID)]
    for lv in ("yaw05", "yaw15", "yaw30"):
        g = O.load(lv, "grid")
        setups.append((lv, "heldout_grid", own_fit, G.take(g, O.test_mask(g)), O.rgb_path(lv, "grid")))
    cands = candidate_grid(5)
    local = (np.abs(cands) <= 0.010 + 1e-9).all(1)
    fixed = (np.abs(cands) < 1e-9).all(1)
    masks = {"fixed": fixed, "local_10mm": local, "wide_25mm": np.ones(len(cands), bool)}
    lat_done = False
    for level, protocol, fit, test, path in setups:
        d, xt, xv, perr, info = G.fold(fit, test, path, dev)
        lo = torch.as_tensor(np.asarray(fit["xy"]).min(0), dtype=torch.float32, device=dev)
        hi = torch.as_tensor(np.asarray(fit["xy"]).max(0), dtype=torch.float32, device=dev)
        p_m = ((xv + 1) / 2 * (hi - lo) + lo).cpu().numpy()  # perceived XY in metres
        te = d["test"]
        shifts = SHIFTS_MM if level == "own" else [0]
        for seed in seeds:
            model = cesn.build_c161(dev, seed)
            model.fit(d["train"], cfg.RIDGE)
            if not lat_done:
                for J in (1, 25, 121, 961):
                    out_rows["latency"].append(dict(candidates=J, reservoirs=2 * J, ms_per_step=latency(model, te, lo, hi, J)))
                lat_done = True
                print("latency", out_rows["latency"], flush=True)
            for sh in shifts:
                rng = np.random.default_rng((seed, sh))
                ang = rng.uniform(0, 2 * np.pi, len(p_m))
                centre = p_m + sh / 1000 * np.stack([np.cos(ang), np.sin(ang)], 1)
                t0 = time.perf_counter()
                L, absxy = joint_history(model, te, centre, cands, lo, hi)
                perc_err = float(np.mean(np.linalg.norm(centre - te["xy"], axis=1)) * 1000)
                for name, m in masks.items():
                    row = dict(level=level, protocol=protocol, seed=seed, shift_mm=sh, search=name,
                               candidates=int(m.sum()), perception_err_mm=perc_err, **metrics(L, te, absxy, m))
                    out_rows["results"].append(row)
                    print(level, protocol, seed, sh, name, {k: row[k] for k in ("acc_n23", "first100_k5", "stopped_pct",
                          "false_stop_pct", "xy_err_mm_n23")}, f"{time.perf_counter() - t0:.0f}s", flush=True)
                cesn.csv_write(OUT / "results.csv", out_rows["results"])
            if seed == seeds[0] and level == "own":
                # no perception at all: the whole fitting workspace at 10 mm
                lo_n, hi_n = lo.cpu().numpy() - 0.02, hi.cpu().numpy() + 0.02
                gx, gy = np.arange(lo_n[0], hi_n[0] + 1e-9, 0.01), np.arange(lo_n[1], hi_n[1] + 1e-9, 0.01)
                ws = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
                t0 = time.perf_counter()
                L, absxy = joint_history(model, te, None, np.ascontiguousarray(np.broadcast_to(ws, (len(te["keys"]),) + ws.shape)), lo, hi)
                row = dict(level=level, protocol=protocol, seed=seed, shift_mm=None, search="no_perception_workspace",
                           candidates=len(ws), perception_err_mm=None, **metrics(L, te, absxy, np.ones(len(ws), bool)))
                out_rows["results"].append(row)
                print(level, protocol, "NO PERCEPTION", len(ws), {k: row[k] for k in ("acc_n23", "first100_k5", "stopped_pct",
                      "false_stop_pct", "xy_err_mm_n1", "xy_err_mm_n23")}, f"{time.perf_counter() - t0:.0f}s", flush=True)
                cesn.csv_write(OUT / "results.csv", out_rows["results"])
    cesn.csv_write(OUT / "latency.csv", out_rows["latency"])


def summarise(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[r["level"], r["protocol"], r["shift_mm"], r["search"]].append(r)
    out = []
    for (lv, pr, sh, se), rr in g.items():
        s = dict(level=lv, protocol=pr, shift_mm=sh, search=se, seeds=len(rr), candidates=rr[0]["candidates"])
        for k in ("perception_err_mm", "acc_n10", "acc_n15", "acc_n23", "acc_n45", "first100_k5", "stopped_pct",
                  "false_stop_pct", "min_lead", "xy_err_mm_n1", "xy_err_mm_n23", "xy_err_mm_n45"):
            v = [r[k] for r in rr if r.get(k) is not None]
            s[k] = float(np.mean(v)) if v else None
            if k in ("stopped_pct", "false_stop_pct", "acc_n23") and v:
                s[k + "_min"], s[k + "_max"] = float(np.min(v)), float(np.max(v))
        out.append(s)
    cesn.csv_write(OUT / "summary.csv", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=G.SEEDS)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = dict(results=[], latency=[])
    run(dev, a.seeds, rows)
    summarise(rows["results"])
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
