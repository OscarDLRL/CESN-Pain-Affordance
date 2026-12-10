# Continuous-action visuomotor CESN (gradient-based context inversion)

Focus: **perception by gradient-based inversion** of a 4-D continuous context through a frozen visuomotor CESN.
The forward model (CESN, ridge readout) is only the means.

Context `theta = [s, reach, goal_x, goal_y]`:
- `s` in [0, 1]: approach blend, 0 = side approach, 1 = over the blade edge. **PAIN = simulated finger contact
  with the edge**, which happens for s between 0.625 and 0.75; predicted as `s_hat > tau` (tau = 0.625 from the
  training lattice).
- `reach`: reach duration 70-125 simulator steps (execution speed; does not cause pain, but ignoring it doubles to
  quadruples the error of s, see `speed`).
- `goal`: grasp point (m).

Pipeline: ManiSkill dataset (897 trajectories, 248 frames) -> autoencoder (128 px, latent 100) -> CESN on
1 of every 5 frames (50 steps) -> inversion: linear inverse map (first guess) + per-episode L-BFGS (10 iterations).

## 1. Setup on a new machine (everything from GitHub)

```
git clone https://github.com/OscarDLRL/CESN-Pain-Affordance.git CESN_Context_Inversion_Pain_Affordance
cd CESN_Context_Inversion_Pain_Affordance && git checkout MM
conda create -n esn python=3.11 -y && conda activate esn
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx: PyTorch >= 2.7, CUDA >= 12.8
pip install "numpy<2" scipy h5py pillow matplotlib
PY=$(which python) ./run_continuous.sh
```
The first stage (`fetch`) downloads the trained autoencoder and the latents of all 897 trajectories (~60 MB) from the
release `continuous-data-v1`; that is all the CESN experiments need, so the dataset (2.4 GB) is not downloaded.
Finished stages (their summaries are in git) are skipped. Versions used on the desktop: torch 2.14.1+cu130,
numpy 1.26.4, scipy 1.17.1, h5py 3.16.0.

To rebuild the dataset and the autoencoder from scratch (optional): a ManiSkill env (`pip install mani_skill==3.0.1`,
Vulkan driver, an X display), then `FORCE=1 PY=... PY_SIM=<maniskill python> ./run_continuous.sh dataset ae_train
ae_export` (dataset ~20 min, autoencoder ~5 min). Results then differ slightly from the published latents.

## 2. Run

```
PY=$(which python) ./run_continuous.sh                      # all unfinished stages
PY=$(which python) ./run_continuous.sh tune_rnn             # one stage
FORCE=1 PY=$(which python) ./run_continuous.sh baseline     # rerun a finished stage
```
Stages (outputs in `CLEAVER_OPTIMIZED/outputs/final/continuous_cont_128_l100_s5/<stage>/`, logs in `logs/`):

| stage | what | time (RTX 3090) |
|---|---|---|
| dataset | generate `datasets/cleaver_continuous/cleaver_continuous.h5` | ~20 min |
| ae_train / ae_export | autoencoder 128 px, latent 100; latents of all 897 trajectories | ~5 + 3 min |
| select | reservoir size/leak/ridge on validation (smallest N within 5 % of best) | ~15 min |
| optimizers | inversion methods and L-BFGS budget on validation | ~3 min |
| main | CESN inversion + forecast, all sets/prefixes/modalities, 5 seeds | ~10 min |
| crossmodal | observe one modality, generate the other (CESN, GRU, LSTM) | ~10 min |
| tune_rnn | GRU/LSTM hidden size and lr on validation (same criterion as CESN) | ~30-60 min |
| baseline | GRU/LSTM inversion + forecast, 5 seeds | ~10 min |
| speed | reach inferred vs held at the mean vs true (oracle) | ~10 min |
| efficiency | one-episode online inversion time, CPU/GPU, CESN dense vs sparse, GRU, LSTM | ~5 min |

An 8 GB laptop GPU should run everything (the largest memory use is the autoencoder cache, ~4 GB); expect it to be
slower. **Timing results depend on the machine**: compare models only within one `efficiency` run.

## 3. State on 2026-12-10 and what is left

Done on the desktop (RTX 3090), latent 100, results in `continuous_cont_128_l100_s5/`:
select (N=3000, leak 0.03, ridge 100), optimizers (10 iterations), main, crossmodal, baseline, efficiency.

To do next, in this order:
1. `tune_rnn` - the GRU/LSTM hyper-parameters were tuned on the old binary dataset; tune them on this one.
2. `FORCE=1 ./run_continuous.sh baseline crossmodal efficiency` - rerun the stages that train GRU/LSTM, so they use
   the tuned values. (`efficiency` timings on the laptop will differ from the desktop's; report one machine.)
3. `speed` - the formal (5-seed) version of the speed ablation (preliminary, 3 seeds: s error at 30 steps on test
   0.006 inferred, 0.025 at the mean speed, 0.011 true speed).
4. Paper: `~/Downloads/CESN_Visuomotor/cesn_visuomotor.tex` still describes the old binary dataset; rewrite with
   this dataset, the gradient focus, SAFE/PAIN as a short application (threshold on s, AUC; s = 0.625 lies on tau
   and is ambiguous by construction).

Key results so far (test, vision + joints, 5 seeds): the linear map alone gets s wrong (0.090 at 10 steps) and
L-BFGS corrects it (0.031; 0.006 at 30 steps, goal 6.2 mm); 16 starts = 1 start; grid (19k points) is not better
and ~20x slower; L-BFGS refinement **helps the CESN but hurts GRU/LSTM** (their context is less identifiable);
online inversion of one episode on CPU: CESN sparse 65 ms (dense 213 ms), GRU/LSTM 35 ms; training 8 s vs 28-39 s.

## 4. Code

- `data.py` splits, stride, normalisation, `Box` (theta <-> normalised), PAIN threshold.
- `model.py` CESN / RNN with the continuous action in the context (reuses `visuomotor/model.py`, `visuomotor/rnn.py`);
  `CESNMD` = modality-dropout variants (validation exploration only, not used in the paper).
- `inversion.py` inverse map, `batched_lbfgs` (independent problems: own memory, line search and stopping per
  episode, so results do not depend on the batch), grid, multistart; `fix=` holds dimensions fixed.
- `experiments.py` the stages above. `visuomotor/model.py`: `set_sparse()` uses the reservoir sparsity with a
  hand-written backward (PyTorch's sparse backward is slow).
