# Visuomotor CESN (branch `MM`)

One CESN learns and generates the visual latent **and** the robot configuration together:

    y(t) = [ z_d(t) (128, dynamic visual latent) ; q(t) (9 Panda joints: 7 arm + 2 fingers) ]   -> 137 values

Context `c = [outcome one-hot, z_static, goal]` (as in the vision paper). Both modalities are fed back; at every
step each modality feeds back its observation if it is observed, its own prediction otherwise. The same network
therefore does autonomous visuomotor generation, cross-modal generation and context inversion. Only the ridge
readout is trained. The reservoir is the vision CESN's (same seed): without q it reproduces the paper's CESN
exactly (checked by `smoke`).

| File | Content |
|---|---|
| `data.py` | latents of the chosen AE + the 9 `qpos` joints from the simulator files (frames 1..222, aligned with the images); normalisation (z: global scale, q: per dimension, train only) |
| `model.py` | `VisuomotorCESN` (`run` with any observed subset of modalities, `fit`), `prefix_loss` (mean over the observed modalities) |
| `inversion.py` | `grid` (paper method, reference), `adam` (gradient descent through the rollout, 3x3 starts per outcome), `adam_warm` (online: goal tracked from one prefix to the next) |
| `experiments.py` | experiments of the plan, below |

## Experiments (plan priority order)
Fitted on train, nothing chosen on test; every experiment reports validation, test (held-out grid) and off-grid
(unseen goals: generalisation, plan item 4).

| # | Plan item | Command | Output (`outputs/final/visuomotor[_<AE>]/`) |
|---|---|---|---|
| 0 | selection (run first) | `experiments select` | `select/` reservoir 1500 / 2000 / 3000 x joint gain 0.3 / 1 / 3 on validation; `selected.json` (smallest reservoir within 2 mm / 0.2 deg of the best), used by all later experiments |
| 1 | autonomous visuomotor reproduction | `experiments reproduce --seeds 42 1 2 3 4 --images` | `reproduce/` joint error (deg), gripper (mm), latent NRMSE, image MSE; ref.: outcome mean |
| 2 | context inversion, gradient vs grid | `experiments inversion --seeds 42 1 2 3 4` | `inversion/` accuracy, goal error, seconds and state updates per episode, observing vision / joints / both |
| 3 | cross-modal generation | `experiments crossmodal --seeds 42 1 2 3 4 --images` | `crossmodal/` vision -> joints and joints -> vision, context inferred (30 %) or true, prefix or streaming |
| 4 | generalisation | (off-grid rows of 1-3) | |
| 5 | computational efficiency | `experiments efficiency` | `efficiency/` reservoir 250 ... 3000: trainable parameters, fit time, ms per step, quality |
| 6 | GRU / LSTM baseline | not yet | |

Run from the repository root: `python -m CLEAVER_OPTIMIZED.visuomotor.experiments <name>`. The autoencoder is
selected with `CESN_AE_RUN=<run>` (default `v6_ref1`, the paper's); results of another AE go to their own folder.

## Open decisions
- **Autoencoder**: smaller V3 (192 px, 4.1 M parameters) being confirmed (`autoencoder/compare.py`); then
  `CESN_AE_RUN=mm_v3`.
- **Reservoir size and joint feedback gain**: chosen by `select` (the MM folder chose 3000 among 1500 / 3000 / 5000).
- **Observation rates**: `every` is one interval or one per modality, e.g. `{'z': 5, 'q': 1}` (camera 4 Hz, joints 20 Hz), as in the MM folder.
- **Joint velocity** in q: not included (the MM folder needed it for the fast/slow task; there is no speed task here).
- **Application (pain / no pain)**: the outcome of the inversion; the stop rule of the vision paper can be rerun
  on the visuomotor model once the main experiments are fixed.
