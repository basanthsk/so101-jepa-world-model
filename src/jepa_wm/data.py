"""LeRobot window dataset: images, proprioceptive state, and action chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from jepa_wm.config import DataConfig


class FrameDataset(Protocol):
    fps: int
    features: dict[str, dict]
    meta: Any

    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> dict[str, Any]: ...


def infer_image_keys(features: dict[str, dict], requested: list[str] | None) -> list[str]:
    if requested:
        missing = [k for k in requested if k not in features]
        if missing:
            raise KeyError(f"Image keys not in dataset: {missing}. Available: {list(features)}")
        return list(requested)
    keys = [
        k
        for k, spec in features.items()
        if spec.get("dtype") in {"video", "image"} or k.startswith("observation.image")
    ]
    if not keys:
        raise KeyError(f"No image features found in {list(features)}")
    return keys


def _as_float_image(image: torch.Tensor) -> torch.Tensor:
    if image.dtype == torch.uint8:
        image = image.float() / 255.0
    else:
        image = image.float()
        if image.max() > 1.5:
            image = image / 255.0
    if image.ndim == 3 and image.shape[0] not in {1, 3} and image.shape[-1] in {1, 3}:
        image = image.permute(2, 0, 1)
    if image.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape {tuple(image.shape)}")
    return image


def augment_window(images: torch.Tensor) -> torch.Tensor:
    """Temporally consistent crop and color jitter for one window.

    images: [T, Cam, C, H, W] in 0..1. The same crop and color transform is
    applied to every frame and camera so the action, not the augmentation,
    explains the change between steps.
    """
    t, cam, c, h, w = images.shape
    flat = images.reshape(t * cam, c, h, w)
    # Random resized crop covering about 90% of the frame, then resize back.
    scale = 0.9
    crop_h = max(1, int(round(h * scale)))
    crop_w = max(1, int(round(w * scale)))
    top = int(torch.randint(0, h - crop_h + 1, (1,)).item())
    left = int(torch.randint(0, w - crop_w + 1, (1,)).item())
    flat = flat[:, :, top : top + crop_h, left : left + crop_w]
    flat = F.interpolate(flat, size=(h, w), mode="bilinear", align_corners=False)
    brightness = 1.0 + float(torch.empty(1).uniform_(-0.15, 0.15))
    contrast = 1.0 + float(torch.empty(1).uniform_(-0.15, 0.15))
    mean = flat.mean(dim=(-2, -1), keepdim=True)
    flat = (flat - mean) * contrast + mean
    flat = (flat * brightness).clamp(0.0, 1.0)
    return flat.reshape(t, cam, c, h, w)


def resize_image(image: torch.Tensor, size: int) -> torch.Tensor:
    image = _as_float_image(image)
    if image.shape[-1] == size and image.shape[-2] == size:
        return image
    return F.interpolate(image.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)


def _feature_dim(features: dict[str, dict], key: str) -> int:
    shape = features[key]["shape"]
    return int(np.prod(shape))


@dataclass
class Normalizer:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor

    def normalize_state(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.state_mean.to(x.device)) / self.state_std.to(x.device)

    def normalize_action(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.action_mean.to(x.device)) / self.action_std.to(x.device)

    def denormalize_action(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.action_std.to(x.device) + self.action_mean.to(x.device)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "state_mean": self.state_mean.cpu(),
            "state_std": self.state_std.cpu(),
            "action_mean": self.action_mean.cpu(),
            "action_std": self.action_std.cpu(),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, torch.Tensor]) -> "Normalizer":
        return cls(**{k: v.float() for k, v in data.items()})

    @classmethod
    def identity(cls, state_dim: int, action_dim: int) -> "Normalizer":
        return cls(
            state_mean=torch.zeros(state_dim),
            state_std=torch.ones(state_dim),
            action_mean=torch.zeros(action_dim),
            action_std=torch.ones(action_dim),
        )


def _stats_tensor(stats: dict[str, Any] | None, key: str, field: str, dim: int) -> torch.Tensor | None:
    if not stats or key not in stats or field not in stats[key]:
        return None
    value = torch.as_tensor(stats[key][field], dtype=torch.float32).reshape(-1)
    if value.numel() != dim:
        return None
    return value


def build_normalizer(dataset: FrameDataset, enabled: bool) -> Normalizer:
    state_dim = _feature_dim(dataset.features, "observation.state")
    action_dim = _feature_dim(dataset.features, "action")
    if not enabled:
        return Normalizer.identity(state_dim, action_dim)
    stats = getattr(getattr(dataset, "meta", None), "stats", None)
    state_mean = _stats_tensor(stats, "observation.state", "mean", state_dim)
    state_std = _stats_tensor(stats, "observation.state", "std", state_dim)
    action_mean = _stats_tensor(stats, "action", "mean", action_dim)
    action_std = _stats_tensor(stats, "action", "std", action_dim)
    if any(t is None for t in (state_mean, state_std, action_mean, action_std)):
        return Normalizer.identity(state_dim, action_dim)
    return Normalizer(
        state_mean=state_mean,
        state_std=state_std.clamp_min(1e-6),
        action_mean=action_mean,
        action_std=action_std.clamp_min(1e-6),
    )


def episode_spans(dataset: FrameDataset) -> list[tuple[int, int, int]]:
    """Return (relative_start, length, episode_index) for the loaded view."""
    meta = getattr(dataset, "meta", None)
    episodes = getattr(meta, "episodes", None)
    selected = getattr(dataset, "episodes", None)
    if episodes is None:
        # Fallback: scan frame metadata. Used by the mock dataset in tests.
        spans: list[tuple[int, int, int]] = []
        start = 0
        prev_ep = None
        length = 0
        for i in range(len(dataset)):
            ep = int(dataset[i]["episode_index"])
            if prev_ep is None:
                prev_ep = ep
            if ep != prev_ep:
                spans.append((start, length, prev_ep))
                start = i
                length = 0
                prev_ep = ep
            length += 1
        if prev_ep is not None:
            spans.append((start, length, prev_ep))
        return spans

    rows = []
    for i in range(len(episodes)):
        row = episodes[i]
        ep_idx = int(row["episode_index"])
        if selected is not None and ep_idx not in set(selected):
            continue
        rows.append((ep_idx, int(row["length"])))
    rows.sort(key=lambda x: x[0])
    spans = []
    offset = 0
    for ep_idx, length in rows:
        spans.append((offset, length, ep_idx))
        offset += length
    return spans


class WindowDataset(Dataset):
    """Sample contiguous windows that stay inside a single episode.

    Each item contains:
      images: [T, Cam, C, H, W]
      state:  [T, S]
      action: [T-1, frame_skip * A]   # stacked raw actions between observations
    where T = horizon + 1.
    """

    def __init__(
        self,
        dataset: FrameDataset,
        cfg: DataConfig,
        normalizer: Normalizer | None = None,
    ) -> None:
        self.dataset = dataset
        self.cfg = cfg
        self.image_keys = infer_image_keys(dataset.features, cfg.image_keys)
        self.state_dim = _feature_dim(dataset.features, "observation.state")
        self.action_dim = _feature_dim(dataset.features, "action")
        self.normalizer = normalizer or build_normalizer(dataset, cfg.normalize_state_action)
        self.augment = False
        self.fps = int(getattr(dataset, "fps", 10))
        span = cfg.horizon * cfg.frame_skip
        self.starts: list[int] = []
        for rel_start, length, _ in episode_spans(dataset):
            last = length - 1 - span
            for t in range(max(0, last + 1)):
                self.starts.append(rel_start + t)
        if not self.starts:
            raise ValueError(
                "No valid windows. Reduce horizon/frame_skip or use longer episodes."
            )

    def __len__(self) -> int:
        return len(self.starts)

    def _read_frame(self, index: int) -> dict[str, Any]:
        return self.dataset[index]

    def window_at(self, start: int) -> dict[str, torch.Tensor]:
        skip = self.cfg.frame_skip
        horizon = self.cfg.horizon
        images = []
        states = []
        actions = []
        for step in range(horizon + 1):
            frame = self._read_frame(start + step * skip)
            cams = [resize_image(frame[key], self.cfg.image_size) for key in self.image_keys]
            images.append(torch.stack(cams, dim=0))
            state = torch.as_tensor(frame["observation.state"], dtype=torch.float32).reshape(-1)
            states.append(self.normalizer.normalize_state(state))
            if step < horizon:
                chunk = []
                for k in range(skip):
                    act_frame = frame if k == 0 else self._read_frame(start + step * skip + k)
                    action = torch.as_tensor(act_frame["action"], dtype=torch.float32).reshape(-1)
                    chunk.append(self.normalizer.normalize_action(action))
                actions.append(torch.cat(chunk, dim=0))
        images_t = torch.stack(images, dim=0)
        if self.augment:
            images_t = augment_window(images_t)
        return {
            "images": images_t,
            "state": torch.stack(states, dim=0),
            "action": torch.stack(actions, dim=0),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.window_at(self.starts[idx])


class SyntheticRobotDataset(Dataset):
    """Tiny deterministic robot-like dataset used by tests and offline smoke runs.

    A 2-D agent moves on a 32x32 canvas. The image draws a square at the agent
    position; state is the position; action is the commanded delta.
    """

    def __init__(
        self,
        episodes: int = 8,
        length: int = 24,
        image_size: int = 32,
        state_dim: int = 2,
        action_dim: int = 2,
        seed: int = 0,
    ) -> None:
        self.fps = 10
        self.episodes = list(range(episodes))
        self.image_size = image_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.features = {
            "observation.image": {"dtype": "image", "shape": [image_size, image_size, 3]},
            "observation.state": {"dtype": "float32", "shape": [state_dim]},
            "action": {"dtype": "float32", "shape": [action_dim]},
        }
        self.meta = _SyntheticMeta(episodes, length)
        rng = np.random.default_rng(seed)
        self._frames: list[dict[str, torch.Tensor]] = []
        for ep in range(episodes):
            pos = rng.uniform(0.2, 0.8, size=(state_dim,)).astype(np.float32)
            for t in range(length):
                # Large enough that the square moves several pixels per step.
                # Tiny actions made consecutive frames nearly identical, so a
                # copy of the current latent hid whether the predictor used actions.
                action = rng.normal(0.0, 0.12, size=(action_dim,)).astype(np.float32)
                image = _draw_agent(pos[:2], image_size)
                self._frames.append(
                    {
                        "observation.image": image,
                        "observation.state": torch.from_numpy(pos.copy()),
                        "action": torch.from_numpy(action.copy()),
                        "episode_index": torch.tensor(ep),
                        "frame_index": torch.tensor(t),
                    }
                )
                pos = np.clip(pos + action[:state_dim], 0.05, 0.95)

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._frames[idx]


class _SyntheticMeta:
    def __init__(self, episodes: int, length: int) -> None:
        self.episodes = None
        self.stats = None
        self.total_episodes = episodes
        self._length = length
        self.camera_keys = ["observation.image"]


def _draw_agent(pos: np.ndarray, size: int) -> torch.Tensor:
    img = torch.zeros(3, size, size)
    x = int(np.clip(pos[0], 0, 1) * (size - 1))
    y = int(np.clip(pos[1], 0, 1) * (size - 1))
    img[0] = 0.15
    img[:, max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = torch.tensor([0.9, 0.2, 0.2])[:, None, None]
    return img


def load_lerobot_dataset(cfg: DataConfig) -> FrameDataset:
    from lerobot.datasets import LeRobotDataset

    episodes = cfg.episodes
    if episodes is None and cfg.max_episodes is not None:
        episodes = list(range(cfg.max_episodes))
    kwargs: dict[str, Any] = {
        "video_backend": cfg.video_backend,
    }
    if cfg.root:
        kwargs["root"] = cfg.root
    if cfg.revision:
        kwargs["revision"] = cfg.revision
    if episodes is not None:
        kwargs["episodes"] = episodes
    return LeRobotDataset(cfg.repo_id, **kwargs)


def build_datasets(cfg: DataConfig) -> tuple[WindowDataset, WindowDataset, Normalizer, dict[str, Any]]:
    if cfg.source == "synthetic":
        raw: FrameDataset = SyntheticRobotDataset(
            episodes=cfg.synthetic_episodes,
            length=cfg.synthetic_length,
            image_size=max(cfg.image_size, 16),
            state_dim=cfg.synthetic_state_dim,
            action_dim=cfg.synthetic_action_dim,
        )
    elif cfg.source == "lerobot":
        raw = load_lerobot_dataset(cfg)
    else:
        raise ValueError(f"Unknown data.source {cfg.source!r}")

    normalizer = build_normalizer(raw, cfg.normalize_state_action)
    train_full = WindowDataset(raw, cfg, normalizer)
    train_full.augment = bool(cfg.augment)
    eval_full = WindowDataset(raw, cfg, normalizer)
    eval_full.augment = False
    # Episode-level split: last 20% of windows is a weak split, so split by episode.
    spans = episode_spans(raw)
    n_eval_ep = max(1, len(spans) // 5) if len(spans) > 1 else 0
    eval_eps = {ep for _, _, ep in spans[-n_eval_ep:]} if n_eval_ep else set()

    train_starts = []
    eval_starts = []
    start_to_ep = {}
    for rel_start, length, ep in spans:
        span = cfg.horizon * cfg.frame_skip
        last = length - 1 - span
        for t in range(max(0, last + 1)):
            start_to_ep[rel_start + t] = ep
    for start in train_full.starts:
        if start_to_ep.get(start) in eval_eps:
            eval_starts.append(start)
        else:
            train_starts.append(start)
    if not train_starts:
        train_starts = list(train_full.starts)
    if not eval_starts:
        eval_starts = list(train_full.starts[-max(1, len(train_full.starts) // 5) :])

    train_ds = _SubsetWindows(train_full, train_starts)
    eval_ds = _SubsetWindows(eval_full, eval_starts)
    info = {
        "image_keys": train_full.image_keys,
        "state_dim": train_full.state_dim,
        "action_dim": train_full.action_dim,
        "n_cameras": len(train_full.image_keys),
        "fps": train_full.fps,
        "train_windows": len(train_ds),
        "eval_windows": len(eval_ds),
        "chunk_action_dim": train_full.action_dim * cfg.frame_skip,
    }
    return train_ds, eval_ds, normalizer, info


class _SubsetWindows(Dataset):
    def __init__(self, base: WindowDataset, starts: list[int]) -> None:
        self.base = base
        self.starts = starts
        self.image_keys = base.image_keys
        self.state_dim = base.state_dim
        self.action_dim = base.action_dim
        self.normalizer = base.normalizer
        self.cfg = base.cfg

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.base.window_at(self.starts[idx])


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=shuffle and len(dataset) >= batch_size,
        pin_memory=torch.cuda.is_available(),
    )
