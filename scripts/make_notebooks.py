"""Generate the portfolio notebooks.

Notebook 02 is left unchanged: it was edited on Colab and the training API
it calls is still valid. Notebook 04 is the SO-101 pick-and-place run.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    path = NB / name
    nbf.write(nb, path)
    print(f"wrote {path}")


REPO_SLUG = "basanthsk/so101-jepa-world-model"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
COLAB_BADGE = "https://colab.research.google.com/assets/colab-badge.svg"

COLAB_SETUP = rf'''
# Clone the GitHub repo on Colab and install it. Safe to rerun.
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "{REPO_URL}"
if IN_COLAB:
    ROOT = Path("/content/so101-jepa-world-model")
    if not (ROOT / "pyproject.toml").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)])
else:
    ROOT = Path.cwd()
    if not (ROOT / "pyproject.toml").exists() and (ROOT.parent / "pyproject.toml").exists():
        ROOT = ROOT.parent
os.chdir(ROOT)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", "."])
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
print("repo root:", ROOT)
print("colab:", IN_COLAB)
'''


def write_so101_notebook() -> None:
    write(
        "04_so101_pickplace_colab.ipynb",
        [
            md(
                "# 04 — SO-101 pick-and-place on Colab\n\n"
                "Headline run on `lerobot/svla_so101_pickplace`. The notebook clones the repo, "
                "picks `so101_t4`, `so101_l4`, or `so101_a100` from the detected GPU, trains with "
                "Drive checkpoints, then evaluates action gain against the no-action, copy-last, "
                "and shuffled-action baselines.\n\n"
                f"[![Open In Colab]({COLAB_BADGE})]"
                f"(https://colab.research.google.com/github/{REPO_SLUG}/blob/main/notebooks/04_so101_pickplace_colab.ipynb)\n\n"
                "**Runtime:** GPU. A free T4 uses `configs/so101_t4.yaml` and is sized for about 60–90 minutes. "
                "L4 and A100 select the larger configs automatically."
            ),
            code(COLAB_SETUP),
            code(
                "import torch\n"
                "gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'\n"
                "print('cuda', torch.cuda.is_available(), gpu)\n"
                "if torch.cuda.is_available():\n"
                "    print('bf16', torch.cuda.is_bf16_supported())\n"
                "name = gpu.upper()\n"
                "if 'A100' in name:\n"
                "    CONFIG = 'configs/so101_a100.yaml'\n"
                "elif 'L4' in name:\n"
                "    CONFIG = 'configs/so101_l4.yaml'\n"
                "else:\n"
                "    CONFIG = 'configs/so101_t4.yaml'\n"
                "print('selected config:', CONFIG)\n"
            ),
            code(
                "# Mount Drive so checkpoints and plots survive a Colab disconnect.\n"
                "from pathlib import Path\n"
                "import sys\n"
                "DRIVE = Path('/content/drive/MyDrive/jepa_wm')\n"
                "if 'google.colab' in sys.modules:\n"
                "    from google.colab import drive\n"
                "    drive.mount('/content/drive')\n"
                "    DRIVE.mkdir(parents=True, exist_ok=True)\n"
                "    CKPT = DRIVE / 'checkpoints' / Path(CONFIG).stem\n"
                "    LOGS = DRIVE / 'logs' / Path(CONFIG).stem\n"
                "    EVAL = DRIVE / 'eval' / Path(CONFIG).stem\n"
                "else:\n"
                "    CKPT = Path('outputs') / Path(CONFIG).stem / 'checkpoints'\n"
                "    LOGS = Path('outputs') / Path(CONFIG).stem / 'logs'\n"
                "    EVAL = Path('outputs') / Path(CONFIG).stem / 'eval'\n"
                "for path in (CKPT, LOGS, EVAL):\n"
                "    path.mkdir(parents=True, exist_ok=True)\n"
                "print('checkpoints:', CKPT)\n"
                "print('eval:', EVAL)\n"
            ),
            md(
                "Training resumes from `last.pt` when that file is already on Drive. "
                "If the session disconnects, reconnect and Run all again."
            ),
            code(
                "from jepa_wm.config import load_config\n"
                "from jepa_wm.train import train\n\n"
                "cfg = load_config(CONFIG, overrides=[\n"
                "    f'train.checkpoint_dir={CKPT}',\n"
                "    f'train.log_dir={LOGS}',\n"
                "    'train.resume=true',\n"
                "])\n"
                "summary = train(cfg)\n"
                "print('held-out action gain:', summary.get('action_gain'))\n"
                "print('action gain by horizon:', summary.get('action_gain_by_horizon'))\n"
                "summary['final_metrics']\n"
            ),
            code(
                "from jepa_wm.evaluate import evaluate\n\n"
                "cfg = load_config(CONFIG, overrides=[\n"
                "    f'train.checkpoint_dir={CKPT}',\n"
                "    f'eval.output_dir={EVAL}',\n"
                "])\n"
                "report = evaluate(cfg)\n"
            ),
            md(
                "## Results\n\n"
                "Action gain is `(no-action error - pred error) / no-action error`. "
                "A world model that uses actions should show a positive gain, and the gain should "
                "usually grow with horizon because a one-step copy of the current frame gets worse "
                "as the arm moves. Copy-last and shuffled-action errors are the other checks. "
                "These numbers are measured by this run. Do not paste CPU smoke numbers here."
            ),
            code(
                "from IPython.display import Markdown, display\n\n"
                "rows = report['results_table']\n"
                "lines = [\n"
                "    '| Horizon | Pred error | No-action error | Copy-last baseline | Shuffled actions | Action gain |',\n"
                "    '| --- | --- | --- | --- | --- | --- |',\n"
                "]\n"
                "for row in rows:\n"
                "    lines.append(\n"
                "        f\"| {int(row['horizon'])} | {row['pred_error']:.4f} | {row['no_action_error']:.4f} | \"\n"
                "        f\"{row['copy_last_error']:.4f} | {row['shuffled_action_error']:.4f} | \"\n"
                "        f\"{100.0 * row['action_gain']:.1f}% |\"\n"
                "    )\n"
                "collapse = report['collapse']\n"
                "lines.append('')\n"
                "lines.append(\n"
                "    f\"Embedding std mean {collapse['embed_std_mean']:.3f}, \"\n"
                "    f\"min {collapse['embed_std_min']:.3f}, \"\n"
                "    f\"fraction of dims below 0.1: {collapse['frac_dims_std_below_0.1']:.3f}, \"\n"
                "    f\"effective rank {collapse['effective_rank']:.2f} / {collapse['embed_dim']}.\"\n"
                ")\n"
                "display(Markdown('\\n'.join(lines)))\n"
                "print('saved plots to', EVAL)\n"
            ),
            code(
                "from IPython.display import Image, display\n"
                "for name in ['horizon_error.png', 'latent_pca.png', 'latent_nn.png', 'embedding_std.png']:\n"
                "    path = EVAL / name\n"
                "    if path.exists():\n"
                "        display(Image(filename=str(path)))\n"
            ),
        ],
    )


def main() -> None:
    NB.mkdir(exist_ok=True)
    write(
        "01_explore_data.ipynb",
        [
            md(
                "# 01 — Explore LeRobot data\n\n"
                "Inspect `lerobot/pusht` (Stage 1) and optionally `lerobot/svla_so101_pickplace` (Stage 2) "
                "through the LeRobot 0.7 `LeRobotDataset` API.\n\n"
                f"[![Open In Colab]({COLAB_BADGE})]"
                f"(https://colab.research.google.com/github/{REPO_SLUG}/blob/main/notebooks/01_explore_data.ipynb)"
            ),
            code(COLAB_SETUP),
            code(
                "from lerobot.datasets import LeRobotDataset\n"
                "import matplotlib.pyplot as plt\n\n"
                "ds = LeRobotDataset('lerobot/pusht', episodes=[0], revision='v3.0', video_backend='pyav')\n"
                "print(ds)\n"
                "print('fps', ds.fps, 'cameras', ds.meta.camera_keys)\n"
                "sample = ds[0]\n"
                "for k, v in sample.items():\n"
                "    print(f'{k:24s}', getattr(v, 'shape', type(v).__name__), getattr(v, 'dtype', ''))\n"
            ),
            code(
                "fig, axes = plt.subplots(1, 4, figsize=(10, 3))\n"
                "for ax, idx in zip(axes, [0, 20, 40, 80]):\n"
                "    img = ds[idx]['observation.image'].permute(1, 2, 0).clamp(0, 1)\n"
                "    ax.imshow(img)\n"
                "    ax.set_title(f'frame {idx}')\n"
                "    ax.axis('off')\n"
                "fig.tight_layout()\n"
            ),
            code(
                "states = [ds[i]['observation.state'].numpy() for i in range(len(ds))]\n"
                "actions = [ds[i]['action'].numpy() for i in range(len(ds))]\n"
                "fig, ax = plt.subplots(1, 2, figsize=(9, 3))\n"
                "ax[0].plot(states); ax[0].set_title('observation.state')\n"
                "ax[1].plot(actions); ax[1].set_title('action')\n"
                "fig.tight_layout()\n"
            ),
            md(
                "## Stage 2 preview\n\n"
                "Uncomment to download one SO-101 episode. The Hub `main` / `v3.0` revision is already v3.0 "
                "even though the dataset card still shows older `info.json` text."
            ),
            code(
                "# so101 = LeRobotDataset('lerobot/svla_so101_pickplace', episodes=[0], revision='v3.0', video_backend='pyav')\n"
                "# print(so101)\n"
                "# print(so101.meta.camera_keys)\n"
                "# frame = so101[0]\n"
                "# print({k: tuple(v.shape) for k, v in frame.items() if hasattr(v, 'shape')})\n"
            ),
        ],
    )
    # notebooks/02_train_colab.ipynb stays as the Colab-edited file. train() is still compatible.
    write(
        "03_evaluate.ipynb",
        [
            md(
                "# 03 — Evaluate\n\n"
                "Horizon error vs copy-last, no-action, and shuffled-action baselines, action gain, "
                "collapse diagnostics, latent PCA, linear probe, and the experimental PushT CEM demo.\n\n"
                f"[![Open In Colab]({COLAB_BADGE})]"
                f"(https://colab.research.google.com/github/{REPO_SLUG}/blob/main/notebooks/03_evaluate.ipynb)"
            ),
            code(COLAB_SETUP),
            code(
                "from pathlib import Path\n"
                "import sys\n"
                "CONFIG = 'configs/pusht_t4.yaml'\n"
                "if 'google.colab' in sys.modules:\n"
                "    CKPT = Path('/content/drive/MyDrive/jepa_wm/checkpoints') / Path(CONFIG).stem\n"
                "    OUT = Path('/content/drive/MyDrive/jepa_wm/eval') / Path(CONFIG).stem\n"
                "else:\n"
                "    CKPT = Path('outputs') / Path(CONFIG).stem / 'checkpoints'\n"
                "    OUT = Path('outputs') / Path(CONFIG).stem / 'eval'\n"
                "from jepa_wm.config import load_config\n"
                "from jepa_wm.evaluate import evaluate\n"
                "cfg = load_config(CONFIG, overrides=[\n"
                "    f'train.checkpoint_dir={CKPT}',\n"
                "    f'eval.output_dir={OUT}',\n"
                "])\n"
                "report = evaluate(cfg)\n"
            ),
            code(
                "from IPython.display import Image, display\n"
                "for name in ['horizon_error.png', 'embedding_std.png', 'latent_pca.png', 'latent_nn.png', 'planning_cem.png']:\n"
                "    path = OUT / name\n"
                "    if path.exists():\n"
                "        display(Image(filename=str(path)))\n"
            ),
            md(
                "Read `metrics.json` next to the plots. Do not treat the CEM numbers as a PushT success rate. "
                "The planner scores latent distance to a goal embedding from the same held-out window."
            ),
        ],
    )
    write_so101_notebook()


if __name__ == "__main__":
    main()
