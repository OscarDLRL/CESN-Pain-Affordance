# CLEAVER_OPTIMIZED

V6 dual-encoder autoencoder (z_static 128 + z_dynamic 128) + CESN C161 (no explicit time).
`CLEAVER/` is the previous attempt (latent 200, time in the CESN context): frozen, nothing here imports it.
Old checkpoints and experiments: `~/CLEAVER_BACKUPS/pre_clean_20261126_181409/`.

## Test it yourself: pick a trajectory and run the CESN on it

The CESN gets **no context** (no SAFE/PAIN, no grasp goal). It reads the first part of a real episode,
infers the outcome and the grasp goal together, and then generates the rest of the episode on its own
(the method of the workshop paper). Run everything from the repository root with the `esn` environment.

**1. See which trajectories you can test** (number, SAFE/PAIN, pair, true goal):
```bash
python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --list
```
Sets: `test` (held-out grid, default), `offgrid` (goals between grid points), `validation`, and `train`
(used to fit the CESN, so not a fair test).

**2. Test one trajectory**, e.g. trajectory 74 (`trajectory_074`, test set):
```bash
python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --trajectory 74
```
**Test trajectory 4 of the off-grid set, and save a GIF:**
```bash
python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --set offgrid --trajectory 4 --gif
```

**3. Change what the CESN sees**
| You want to ... | Add |
|---|---|
| test several trajectories | `--trajectory 72 73 80` |
| test both trajectories (SAFE and PAIN) of a pair | `--pair 40` |
| let it read less / more of the episode (default 30 %) | `--percent 10` or `--steps 23` |
| use a slower camera (one real frame every 5 steps) | `--k 5` |
| use another reservoir seed (paper: 42, 1, 2, 3, 4) | `--seed 3` |
| save a GIF: real \| CESN with inferred context \| CESN with true context | `--gif` |

**4. What you get** (example output of the off-grid command above):
```
trajectory_004 (pair 2)
  outcome : true SAFE, inferred SAFE  -> correct
  goal    : true (17, -41) mm, inferred (20, -40) mm  -> error 3.2 mm
  forecast of the remaining 155 steps (latent NRMSE, lower is better): inferred context 0.39, true context 0.39
  while reading more of the episode:  5%: SAFE 17mm  10%: SAFE 18mm  20%: SAFE 13mm  30%: SAFE 3mm  50%: SAFE 13mm  70%: SAFE 13mm
```
- `outcome`: SAFE/PAIN inferred from the observed frames.
- `goal`: inferred grasp goal on the table and its distance to the true one.
- `forecast`: error of the frames the CESN generated alone (normalized latent; the true-context value is the
  best it could do with a perfect context).
- `while reading more of the episode`: the same inference if it had stopped at 5, 10, ... % of the episode.

Reports go to `CLEAVER_OPTIMIZED/outputs/final/goal_inversion/my_tests/` (`.json`, and `.gif` with `--gif`).
Takes a few seconds per trajectory on the GPU. Needs the trained autoencoder and its latents in
`CLEAVER_OPTIMIZED/outputs/autoencoder/` and the datasets in `datasets/` (see Pipeline below).
More options: `python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --help`.
Reproduce the paper numbers: [`CLEAVER_OPTIMIZED/goal_inversion/README.md`](CLEAVER_OPTIMIZED/goal_inversion/README.md).

## Layout
```
config.py                 single source of truth (paths, split, REFERENCE_FRAME=1, dims, C161)
data.py                   dataset access; the reference frame is applied only here / in extract_latents
autoencoder/model.py      V6DualEncoder (loads old V6Compact128 checkpoints)
autoencoder/losses.py     V6 objective
autoencoder/train.py      two-stage training (static, then dynamic with static frozen)
autoencoder/extract_latents.py
cesn/model.py             CESN C161, latent loading, normalisation, context inversion
cesn/train.py             fit + oracle + inversion
analysis/reconstruction.py  static / settle / moving-region errors + panels
experiments/ae_benchmark.py AE candidates comparison
outputs/                  (git-ignored) autoencoder/<run>/{autoencoder.pt, latents.h5, cesn_c161/, analysis/}
```

## Reference frame
The cleaver drops ~14.7 mm between frame 0 and 1 (physics settling) and is static
afterwards until grasped. Frame 0 as reference puts that drop into every delta
(knife edges "move" with the arm). Everything uses frame 1; sequences are frames 1..222.

## Pipeline (run from the repository root)
```
python -m CLEAVER_OPTIMIZED.autoencoder.train --run v6_ref1
python -m CLEAVER_OPTIMIZED.autoencoder.extract_latents --run v6_ref1
python -m CLEAVER_OPTIMIZED.cesn.train --ae-run v6_ref1                 # validation
python -m CLEAVER_OPTIMIZED.analysis.reconstruction --checkpoint outputs/autoencoder/v6_ref1/autoencoder.pt
```
Smoke test: `--run smoke --smoke` on train.
