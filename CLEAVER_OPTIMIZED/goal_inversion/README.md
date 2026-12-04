# Goal inversion (cleaver dataset)

> **Test a trajectory yourself:** `python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --list`, then e.g.
> `--trajectory 74` or `--set offgrid --trajectory 4 --gif`. Full guide in the [repository README](../../README.md#test-it-yourself-pick-a-trajectory-and-run-the-cesn-on-it).

The deployed CESN inverts only SAFE/PAIN; the goal XY (grasp / potential damage position) comes from
perception. Here the CESN infers **both** SAFE/PAIN and the goal from the observed prefix. The forward model
has the goal as an explicit context input and is fitted with the true goal. Nothing outside this folder changes.

## Architectures (`common.py`)
| | Context (reservoir input) | Readout |
|---|---|---|
| `A1_static` | [one-hot, z_static (128), goal (2)] (deployed context) | [1, one-hot, goal, r] |
| `A2_goal_only` | [one-hot, goal (2)]: the scene reaches the reservoir only through the goal | [1, one-hot, goal, r] |

Both use the same reservoir weights per seed; in A2 the static rows of W_in are dropped. Fitting, ridge and
observation schedule (camera every 5 steps, own prediction as feedback in between) are the deployed ones.

## Inversion methods (`methods/`)
| Method | Idea | Incremental (stop rule) | Uses perception |
|---|---|---|---|
| `references.true_goal` | goal = simulator goal; only the label is inverted (upper bound) | yes | no |
| `references.perceived_goal` | goal = perception; only the label is inverted (deployed pipeline) | yes | yes |
| `grid` | every (label, goal) on a 5 mm grid over the search box | yes | no |
| `coarse_to_fine` | 20 mm grid, then +-20 mm @ 5 mm, then +-5 mm @ 1 mm, per prefix | no | no |
| `adam` | gradient through the rollout (BPTT), 9 starts x 2 labels | no | no |
| `levenberg_marquardt` | Gauss-Newton with damping, finite-difference Jacobian, 9 starts x 2 labels | no | no |
| `cem` | cross-entropy method (derivative-free population search) | no | no |
| `map_prior` | grid loss + lam * \|g - g_perceived\|^2, lam chosen on validation | yes | yes (as a prior) |

Search box = fitting goals' bounding box +- 20 mm. The label is the hypothesis whose best goal has the lower
loss (profile over the goal).

## Protocol
Fit on train (6 grid positions), choose lam on validation (1 position), report test (2 held-out grid
positions) and off-grid (4 positions). Nothing is chosen on test. Prefixes n = 1 ... 222 control steps.

```bash
PYTHONPATH=$PWD python -m CLEAVER_OPTIMIZED.goal_inversion.run [--arch ...] [--method ...] [--seeds ...]
```
Outputs: `outputs/final/goal_inversion/<arch>/<method>/{summary,per_episode,stop,forecast}.csv`,
`<arch>/forward.csv`, `<arch>/map_prior/lambda_selection_seed*.csv`, `summary_all.csv`.

## Workshop paper results (joint grid inversion, five reservoir seeds 42, 1, 2, 3, 4)
All use `A1_static` fitted on train and the 5 mm grid; inversion and forecast read every frame of the prefix
(k = 1), the stop rule every fifth frame (k = 5).

| Script | What | Outputs (`outputs/final/goal_inversion/A1_static/`) |
|---|---|---|
| `grid_k.py --k 1 5` | outcome accuracy and goal error vs prefix; stop rule (k = 5) | `grid_k<k>/seed<s>/`, `grid_k<k>/summary_mean.csv`, `grid_k5/stop_mean.csv` |
| `forecast_baselines.py` | latent forecast NRMSE vs simple references (paper Table III) | `grid_k1/forecast_baselines.csv` (mean, sd), `_seeds.csv` |
| `paper_inverse.py --dest DIR` | image MSE of generated frames; paper Figs. 5 and 6 | `grid_k1/image_mse.csv`, `DIR/08_*.png`, `DIR/09_*.png` |
| `test_trajectory.py` | **test any trajectory yourself** (grid inversion, as in the paper) | `my_tests/` (not tracked) |
| `forecast_gif.py` | inverse-then-forecast GIFs (Adam inversion) | `gifs/` (not tracked) |

```bash
python -m CLEAVER_OPTIMIZED.goal_inversion.grid_k --k 1 5
python -m CLEAVER_OPTIMIZED.goal_inversion.forecast_baselines
python -m CLEAVER_OPTIMIZED.goal_inversion.paper_inverse --dest <paper_figures>
```
The readout-training study (teacher forcing vs. feedback noise vs. closed-loop refit) is in `../forecast_training/`.
