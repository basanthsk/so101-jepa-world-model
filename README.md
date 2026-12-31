# Action-conditioned JEPA world model for LeRobot

## Quickstart in 3 steps

1. Open the SO-101 pick-and-place notebook in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/basanthsk/so101-jepa-world-model/blob/main/notebooks/04_so101_pickplace_colab.ipynb)
   The older PushT training notebook is still at [notebooks/02_train_colab.ipynb](https://colab.research.google.com/github/basanthsk/so101-jepa-world-model/blob/main/notebooks/02_train_colab.ipynb).
2. Choose a GPU runtime: Runtime → Change runtime type → GPU. L4 or A100 is preferred; T4 works with the `*_t4.yaml` configs.
3. Run all. The first cell clones `https://github.com/basanthsk/so101-jepa-world-model` and installs the package. Colab will ask once for Google Drive access so checkpoints survive a disconnect.

A small latent world model for robot trajectories. It reads Hugging Face LeRobot datasets, predicts future embeddings from images, proprioceptive state, and actions, and evaluates those predictions against simple baselines. The code is sized for Google Colab and Kaggle GPUs, including sessions that disconnect.

Author: Basanth Kalanoor.

## Why this exists

A robot policy such as SmolVLA maps observations to actions. A world model asks a different question: given the current observation and a candidate action sequence, what will the scene look like next? That question is useful as a policy evaluator. If a latent model can roll a SmolVLA action chunk forward and the predicted future disagrees with a successful demonstration, the rollout is a candidate failure before the arm finishes the motion.

This repository is the first step toward that evaluator on an SO-101 arm. Stage 1 debugs the training loop on `lerobot/pusht`. Stage 2 trains on real SO-101 pick-and-place data, `lerobot/svla_so101_pickplace`. An optional config covers the simulated `lerobot/so101_sim_blue_cube` task.

The model is a joint-embedding predictive architecture. It predicts future latents. It does not reconstruct pixels.

## Architecture

```mermaid
flowchart LR
    img["Images at t"] --> enc["Online encoder"]
    state["State at t"] --> enc
    enc --> z["Latent z_t"]
    z --> pred["Action-conditioned predictor"]
    act["Action chunk a_t"] --> pred
    state --> pred
    pred --> zhat["Predicted z_t+1 ... z_t+H"]
    fut["Future images and state"] --> tgt["EMA target encoder"]
    tgt --> ztgt["Target latents"]
    zhat --> loss["Smooth L1 in latent space"]
    ztgt --> loss
    z --> vic["VICReg variance and covariance"]
```

Training details:

- The online encoder sees the current images and state. Cameras are encoded separately and averaged.
- The target encoder is an exponential moving average of the online encoder. Targets are stop-gradient.
- The predictor rolls forward autoregressively for `horizon` steps. With `frame_skip > 1`, each step consumes a stack of skipped actions.
- The predictor sees the start proprioceptive state only. Future ground-truth state is not an input. On the SO-101 dataset, `action` is a joint-position target and `observation.state` is the measured joints, so a future state would already contain the action outcome.
- Actions are embedded and applied with FiLM at every predictor layer, and also concatenated at the predictor input. The head predicts a latent delta.
- Collapse is discouraged by the EMA target, stop-gradient, and VICReg-style variance and covariance terms on the online embeddings and on the pre-LayerNorm fused features.
- Auxiliary losses: inverse dynamics from consecutive online latents, a visual readout of current state, and a next-state readout from the action-conditioned rollout. A hinge asks the true-action rollout to beat a shuffled-action rollout.
- A second predictor with the same capacity never sees actions. It is trained as an evaluation baseline.
- Action gain at each horizon is `(no_action_error - pred_error) / no_action_error`. Evaluation also reports copy-last and shuffled-action errors.

Inspirations, not reproductions:

- I-JEPA: Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243), CVPR 2023. EMA target encoder and latent prediction.
- V-JEPA: Bardes et al., [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471), 2024.
- V-JEPA 2 and V-JEPA 2-AC: Assran et al., [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), 2025. Action-conditioned latent prediction and image-goal planning.
- DINO-WM: Zhou et al., [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983), ICML 2025. Frozen visual features and latent planning, including PushT.
- VICReg: Bardes, Ponce, LeCun, [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906), ICLR 2022.

This implementation is much smaller than those systems. The default encoder is a CNN or a small ViT trained from scratch. `dinov2_small` is an optional frozen ablation.

## Data

Verified against LeRobot **0.7.1** (released 10 December 2026). Datasets load with:

```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht", revision="v3.0", video_backend="pyav")
```

The Hub `main` / `v3.0` revisions of the three datasets below are already `codebase_version: v3.0`. The public dataset cards still show older `info.json` text from earlier revisions. LeRobot 0.7 reads v3.0. Pin `lerobot[dataset]==0.7.1` and `revision: v3.0`.

| Dataset | Role | What the loader uses |
| --- | --- | --- |
| `lerobot/pusht` | Stage 1 debug | `observation.image` 96x96, state dim 2, action dim 2, 10 fps, 206 episodes |
| `lerobot/svla_so101_pickplace` | Stage 2 headline | cameras `observation.images.up` and `observation.images.side` at 640x480, state and action dim 6, 30 fps, 50 episodes |
| `lerobot/so101_sim_blue_cube` | Optional sim | cameras `observation.images.front` and `observation.images.wrist`, state and action dim 6, 30 fps, 200 episodes |

Images are resized to the config `image_size`. State and action are normalized with the dataset `meta.stats` when those statistics are present.

## Install

Python 3.12 or newer. LeRobot 0.7.1 requires `torch>=2.7,<2.16`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
```

On Colab, CUDA builds of torch are already installed. `pip install -e .` is enough.

Optional extras: `pip install -e ".[wandb]"`, `pip install -e ".[pusht]"` for the gym PushT rollout, `pip install wandb` is also enough for logging.

## Quickstart

CPU smoke test on synthetic windows. This checks the training and evaluation path without downloading a dataset:

```bash
jepa-wm-train --config configs/smoke_cpu.yaml
jepa-wm-eval --config configs/smoke_cpu.yaml
```

Short real-data check on four PushT episodes:

```bash
jepa-wm-train --config configs/smoke_pusht_cpu.yaml
jepa-wm-eval --config configs/smoke_pusht_cpu.yaml
```

Stage 1 on a T4:

```bash
jepa-wm-train --config configs/pusht_t4.yaml
jepa-wm-eval --config configs/pusht_t4.yaml
```

Headline Stage 2 run on Colab Pro:

```bash
jepa-wm-train --config configs/so101_l4.yaml    # L4 24 GB
jepa-wm-train --config configs/so101_a100.yaml  # A100 40 GB
```

Checkpoints go to `train.checkpoint_dir`. If `last.pt` is present and `train.resume` is true, training continues from that step. Point the directory at Google Drive on Colab.

TensorBoard logs go to `train.log_dir`. Set `train.wandb: true` to also log to Weights & Biases.

## Configs and estimated runtime

Runtimes below are estimates for a single Colab session, including dataset download on a warm cache. They were **not** measured on a GPU in the authoring environment, which had no GPU. Treat them as planning numbers, then replace them with measured wall times after the first Colab run.

| Config | Hardware | Model | Image | Horizon | Steps | Estimated runtime |
| --- | --- | --- | --- | --- | --- | --- |
| `smoke_cpu.yaml` | CPU | CNN, 32-d | 32 | 2 | 40 | measured: a few seconds |
| `smoke_pusht_cpu.yaml` | CPU | CNN, 64-d | 64 | 2 | 30 | measured: under a minute |
| `pusht_t4.yaml` | T4 16 GB | CNN, 128-d | 96 | 8 | 8000 | estimate: 1-2 hours |
| `pusht_l4.yaml` | L4 24 GB | ViT-Tiny | 128 | 8 | 12000 | estimate: 1-2 hours |
| `pusht_a100.yaml` | A100 40 GB | ViT-S | 224 | 8 | 15000 | estimate: 1-2 hours |
| `so101_t4.yaml` | T4 16 GB | CNN, 128-d, 1 camera | 96 | 8 | 4500 | estimate: 60-90 min |
| `so101_l4.yaml` | L4 24 GB | ViT-S, 2 cameras | 128 | 8 | 15000 | estimate: 2-4 hours |
| `so101_a100.yaml` | A100 40 GB | ViT-S, 2 cameras | 224 | 12 | 20000 | estimate: 2-4 hours |
| `so101_sim_blue_cube_l4.yaml` | L4 24 GB | ViT-S, 1 camera | 128 | 8 | 12000 | estimate: 2-4 hours |
| `dinov2_ablation_t4.yaml` | T4 16 GB | frozen DINOv2-small | 98 | 4 | 6000 | estimate: 1-2 hours |

T4 configs use fp16. L4 and A100 configs use bf16. `train.amp_dtype: auto` picks bf16 when the GPU supports it.

The Stage 2 headline experiment is `notebooks/04_so101_pickplace_colab.ipynb`, which selects `so101_t4.yaml`, `so101_l4.yaml`, or `so101_a100.yaml` from the detected GPU. The T4 config uses one camera, 96 px, horizon 8, frame skip 3, episode-level eval split, and train-time crop and color jitter. Its 60-90 min figure is a planning estimate, not a measured Colab wall time.

## Evaluation

`jepa-wm-eval` writes `metrics.json` and plots under `eval.output_dir`.

- **Horizon error.** Latent MSE between the autoregressive prediction and the EMA target, at each rollout step. Compared with copy-last-latent, the no-action predictor, and a shuffled-action rollout of the same model.
- **Action gain.** `(no_action_error - pred_error) / no_action_error` at each horizon. A world model that uses actions should show a positive gain, and the shuffled-action error should be worse than the true-action error.
- **Collapse diagnostics.** Mean and minimum per-dimension standard deviation, fraction of dimensions with std below 0.1, and effective rank of the embedding matrix.
- **Linear probe.** Ridge regression from the **visual** embedding, before state fusion, to robot state. The fused latent already receives state as an input, so probing it would be trivial.
- **Planning, experimental.** CEM in latent space toward a goal image from the same held-out window. The score is latent distance, not PushT success. If `gym-pusht` is installed, an optional environment rollout is attempted and labeled separately.

## Results

### What the first PushT T4 run showed

`configs/pusht_t4.yaml` was trained for 8000 steps on a Colab T4 in 56 minutes. Final metrics: loss 0.5307, pred loss 0.3459, no-action loss 0.3484, variance loss 0.0217, covariance loss 1.900, embedding std mean 1.054, min 0.775, fraction of dimensions below 0.1 equal to 0. The representation did not collapse. The action-conditioned predictor was less than 1% better than the no-action predictor, so that checkpoint was not a world model.

The code path explains the failure. The rollout was given the ground-truth proprioceptive state at every future step. On PushT that state is the pusher position. On SO-101 the action is a joint-position target and the state is the measured joints, so the next state already contains the action. The no-action baseline saw the same future state, and both predictors could ignore the action input. A 2-D action concatenated once into a 132-D vector was also easy to ignore, and consecutive frames at `frame_skip=1` made copying the current latent a strong shortcut.

The training code now rolls out from the start state only, conditions every predictor layer on an action embedding, predicts a latent delta, and scores action gain, copy-last error, and shuffled-action error.

### CPU checks after the change

These are short CPU runs on this repository's verification machine, which has no GPU. They are not the Colab headline results.

Short PushT check on the updated code: `configs/smoke_pusht_cpu.yaml` overrides, 6 episodes, 300 steps, image 64, horizon 4, frame skip 2, batch 8, CPU. Eval used 48 spaced held-out windows.

| Horizon | Pred error | No-action error | Copy-last | Shuffled actions | Action gain |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0722 | 0.0625 | 0.2285 | 0.1024 | -15.5% |
| 2 | 0.0420 | 0.0461 | 0.2510 | 0.1229 | 8.9% |
| 3 | 0.0492 | 0.0624 | 0.2780 | 0.1812 | 21.1% |
| 4 | 0.0704 | 0.0895 | 0.3078 | 0.2372 | 21.3% |

Mean action gain was 10.2%. Horizon 1 is worse than the no-action baseline. From horizon 2 the gain is positive and higher than at horizon 1. Shuffled actions are worse than the true actions at every horizon. Embedding std mean was 0.595, min 0.301, and no dimension had std below 0.1. Effective rank was 4.66 / 64. Visual probe R^2 was -2.40 on this short run.

Short SO-101 check, CPU, not the T4 config: `configs/so101_t4.yaml` with 6 episodes, 400 steps, image 64, horizon 4, frame skip 3, batch 4, one camera, CNN width reduced to `[16, 32, 64]`, embed dim 64. Eval used 40 windows spaced across the held-out episodes.

| Horizon | Pred error | No-action error | Copy-last | Shuffled actions | Action gain |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0405 | 0.0395 | 0.0838 | 0.1062 | -2.5% |
| 2 | 0.0404 | 0.0492 | 0.1286 | 0.2529 | 17.8% |
| 3 | 0.0487 | 0.0766 | 0.1946 | 0.4364 | 36.5% |
| 4 | 0.0649 | 0.1121 | 0.2597 | 0.6091 | 42.1% |

Mean action gain was 29.9%. Horizon 1 is slightly negative. From horizon 2 the gain is positive and increases. Shuffled-action error rises faster than the true-action error. Embedding std mean was 0.643, min 0.490, and no dimension had std below 0.1. Effective rank was 3.89 / 64, and the visual linear probe R^2 was -1.80, so this short run uses actions but has not learned a strong visual state readout.

Eval windows are stored in episode order. Scoring only the first adjacent windows made the SO-101 collapse stats look collapsed, because those frames are nearly the same pose. Evaluation now scores evenly spaced held-out windows.

A 2000-step synthetic check with 24 episodes had held-out action gain between -0.1% and -4.2% across horizon 4, while shuffled-action error stayed higher than true-action error. That synthetic set is too small and the held-out action gain is not a success.

### TODO: Stage 1 PushT GPU

- [ ] `pusht_t4.yaml` horizon plot and metrics after the action-conditioning fix
- [ ] `pusht_l4.yaml` or `pusht_a100.yaml` horizon plot and metrics
- [ ] DINOv2 ablation comparison

### TODO: Stage 2 SO-101 headline

- [ ] `so101_t4.yaml`, `so101_l4.yaml`, or `so101_a100.yaml` horizon table from `notebooks/04_so101_pickplace_colab.ipynb`
- [ ] Collapse diagnostics after the full run
- [ ] Visual linear probe R^2 on held-out episodes

Do not copy the CPU numbers above into these GPU slots.

## Colab steps

1. Open `notebooks/04_so101_pickplace_colab.ipynb` in Colab from the badge at the top of this README.
2. Runtime → Change runtime type → GPU. The notebook selects `so101_t4.yaml`, `so101_l4.yaml`, or `so101_a100.yaml` from the GPU name. A T4 uses the T4 config.
3. Run all. The first cell clones the GitHub repo and installs the package, then the notebook mounts Drive at `/content/drive/MyDrive/jepa_wm`, trains with resume enabled, evaluates, and writes the results table and plots back to Drive.
4. If the session disconnects, reconnect, rerun the notebook, and leave `train.resume=true`. Training continues from `last.pt` on Drive.
5. Paste the measured SO-101 metrics into the Results TODOs. Do not copy the CPU numbers into the GPU result slots.

`notebooks/02_train_colab.ipynb` is the older PushT training notebook. `notebooks/03_evaluate.ipynb` evaluates a saved checkpoint. `notebooks/01_explore_data.ipynb` loads one PushT episode and plots frames, state, and actions.

`notebooks/01_explore_data.ipynb` loads one PushT episode and plots frames, state, and actions.

## Tests

```bash
pytest -q
```

The suite covers tensor shapes, rollout loss shapes, the action-gain metric, the check that a rollout does not read future proprioception, the latent loss and stop-gradient, the EMA update, the window dataset on a mock LeRobot object, and a short CPU train/eval smoke run.

## Repository layout

```
configs/                 YAML experiments for CPU, T4, L4, and A100
notebooks/               explore, train, evaluate, SO-101 pick-and-place
src/jepa_wm/             library
tests/                   pytest
scripts/make_notebooks.py
```

## Limitations

- The encoder pools each image to one vector. Spatial layout is weaker than the patch tokens used by DINO-WM and V-JEPA 2-AC.
- Multi-step rollout feeds the predicted latent back into the predictor and reuses the start state. It does not predict future proprioception as an extra decoder, aside from the linear next-state readout used as a training loss.
- The CEM demo reuses the start state at every imagined step and scores latent distance. It is not a success-rate benchmark.
- SO-101 configs have not been trained to completion in this repository yet.
- DINOv2-small downloads weights from torch.hub on first use.
- Video decode on CPU is slow. The T4/L4/A100 configs set `num_workers` for that reason.

## Roadmap

1. Finish the PushT and SO-101 GPU runs and fill the Results TODOs with measured plots.
2. Collect real SO-101 rollouts from SmolVLA, labeled success or failure.
3. Train or freeze this world model on those rollouts and test whether latent prediction error, or a small classifier on predicted latents, separates successful SmolVLA executions from failures.
4. If the pooled latent is the bottleneck, switch the predictor to patch tokens, closer to DINO-WM and V-JEPA 2-AC.
5. Add closed-loop planning on the real arm only after the open-loop prediction metrics beat the copy-last and no-action baselines.

## License

MIT. LeRobot datasets keep their own licenses: PushT is MIT, the SO-101 datasets listed here are Apache-2.0.
