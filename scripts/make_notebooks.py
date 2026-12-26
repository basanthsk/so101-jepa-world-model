"""Generate the three portfolio notebooks."""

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


COLAB_SETUP = r'''
# Works on Colab and locally. On Colab, clone your GitHub repo first.
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = os.environ.get("JEPA_WM_REPO", "https://github.com/GITHUB_USERNAME/REPO_NAME.git")
ROOT = Path("/content/REPO_NAME") if IN_COLAB else Path.cwd()
if IN_COLAB and not (ROOT / "pyproject.toml").exists():
    subprocess.check_call(["git", "clone", REPO_URL, str(ROOT)])
os.chdir(ROOT)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
print("repo root:", ROOT)
print("colab:", IN_COLAB)
'''


def main() -> None:
    NB.mkdir(exist_ok=True)
    write(
        "01_explore_data.ipynb",
        [
            md(
                "# 01 — Explore LeRobot data\n\n"
                "Inspect `lerobot/pusht` (Stage 1) and optionally `lerobot/svla_so101_pickplace` (Stage 2) "
                "through the LeRobot 0.7 `LeRobotDataset` API.\n\n"
                "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                "(https://colab.research.google.com/github/GITHUB_USERNAME/REPO_NAME/blob/main/notebooks/01_explore_data.ipynb)\n\n"
                "Replace `GITHUB_USERNAME/REPO_NAME` after the repo is on GitHub."
            ),
            code("%pip install -q 'lerobot[dataset]==0.7.1' matplotlib pillow"),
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
    write(
        "02_train_colab.ipynb",
        [
            md(
                "# 02 — Train on Colab (resume-safe)\n\n"
                "One-click path: install, mount Drive, train, resume after a disconnect.\n\n"
                "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                "(https://colab.research.google.com/github/GITHUB_USERNAME/REPO_NAME/blob/main/notebooks/02_train_colab.ipynb)\n\n"
                "Replace `GITHUB_USERNAME/REPO_NAME` after the repo is on GitHub.\n\n"
                "**Runtime:** GPU. Prefer L4 or A100 on Colab Pro. T4 configs remain as fallbacks."
            ),
            code(COLAB_SETUP),
            code(
                "import sys, subprocess, torch\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.'])\n"
                "print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n"
                "if torch.cuda.is_available():\n"
                "    print('bf16', torch.cuda.is_bf16_supported())\n"
            ),
            code(
                "# Mount Drive so checkpoints survive a Colab disconnect.\n"
                "from pathlib import Path\n"
                "import sys\n"
                "DRIVE = Path('/content/drive/MyDrive/jepa_wm')\n"
                "if 'google.colab' in sys.modules:\n"
                "    from google.colab import drive\n"
                "    drive.mount('/content/drive')\n"
                "    DRIVE.mkdir(parents=True, exist_ok=True)\n"
                "    CKPT = DRIVE / 'checkpoints'\n"
                "    LOGS = DRIVE / 'logs'\n"
                "else:\n"
                "    CKPT = Path('outputs/colab/checkpoints')\n"
                "    LOGS = Path('outputs/colab/logs')\n"
                "CKPT.mkdir(parents=True, exist_ok=True)\n"
                "LOGS.mkdir(parents=True, exist_ok=True)\n"
                "print('checkpoints:', CKPT)\n"
            ),
            md(
                "## Choose a config\n\n"
                "| GPU | Stage 1 | Stage 2 headline |\n"
                "| --- | --- | --- |\n"
                "| T4 16 GB | `configs/pusht_t4.yaml` | `configs/so101_t4.yaml` |\n"
                "| L4 24 GB | `configs/pusht_l4.yaml` | `configs/so101_l4.yaml` |\n"
                "| A100 40 GB | `configs/pusht_a100.yaml` | `configs/so101_a100.yaml` |\n\n"
                "Start with PushT. After that run looks sane, switch `CONFIG` to the SO-101 headline config."
            ),
            code(
                "CONFIG = 'configs/pusht_t4.yaml'  # change to so101_l4.yaml or so101_a100.yaml on Colab Pro\n"
                "from jepa_wm.config import load_config\n"
                "from jepa_wm.train import train\n\n"
                "cfg = load_config(CONFIG, overrides=[\n"
                "    f'train.checkpoint_dir={CKPT / Path(CONFIG).stem}',\n"
                "    f'train.log_dir={LOGS / Path(CONFIG).stem}',\n"
                "    'train.resume=true',\n"
                "])\n"
                "summary = train(cfg)\n"
                "summary\n"
            ),
            md(
                "If the session dies, reconnect, rerun the cells above, and leave `train.resume=true`. "
                "Training continues from `last.pt` on Drive."
            ),
            code("%load_ext tensorboard\n%tensorboard --logdir {LOGS}"),
        ],
    )
    write(
        "03_evaluate.ipynb",
        [
            md(
                "# 03 — Evaluate\n\n"
                "Horizon error vs copy-last and no-action baselines, collapse diagnostics, linear probe, "
                "and the experimental PushT CEM demo.\n\n"
                "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                "(https://colab.research.google.com/github/GITHUB_USERNAME/REPO_NAME/blob/main/notebooks/03_evaluate.ipynb)\n\n"
                "Replace `GITHUB_USERNAME/REPO_NAME` after the repo is on GitHub."
            ),
            code(COLAB_SETUP),
            code(
                "import sys, subprocess\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.'])\n"
            ),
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
                "for name in ['horizon_error.png', 'embedding_std.png', 'planning_cem.png']:\n"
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


if __name__ == "__main__":
    main()
