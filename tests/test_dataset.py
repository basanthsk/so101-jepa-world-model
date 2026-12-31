import torch

from jepa_wm.config import DataConfig
from jepa_wm.data import SyntheticRobotDataset, WindowDataset, augment_window, build_datasets, infer_image_keys


class MockLeRobot:
    """Minimal stand-in for LeRobotDataset used by the window builder."""

    def __init__(self) -> None:
        self.fps = 10
        self.episodes = [0, 1]
        self.features = {
            "observation.image": {"dtype": "video", "shape": [16, 16, 3]},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
        }
        self.meta = type("Meta", (), {"episodes": None, "stats": None, "camera_keys": ["observation.image"]})()
        self._frames = []
        for ep, length in [(0, 10), (1, 8)]:
            for t in range(length):
                self._frames.append(
                    {
                        "observation.image": torch.rand(3, 16, 16),
                        "observation.state": torch.tensor([float(t), float(ep)]),
                        "action": torch.tensor([0.1, -0.1]),
                        "episode_index": torch.tensor(ep),
                        "frame_index": torch.tensor(t),
                    }
                )

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int):
        return self._frames[idx]


def test_infer_image_keys():
    keys = infer_image_keys(
        {
            "observation.images.up": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.state": {"dtype": "float32", "shape": [6]},
            "action": {"dtype": "float32", "shape": [6]},
        },
        None,
    )
    assert keys == ["observation.images.up"]


def test_window_shapes_and_episode_boundaries():
    raw = MockLeRobot()
    cfg = DataConfig(image_size=16, frame_skip=2, horizon=2, normalize_state_action=False, image_keys=["observation.image"])
    ds = WindowDataset(raw, cfg)
    sample = ds[0]
    assert sample["images"].shape == (3, 1, 3, 16, 16)
    assert sample["state"].shape == (3, 2)
    assert sample["action"].shape == (2, 4)  # frame_skip * action_dim
    # Windows never cross the episode break at index 10.
    for start in ds.starts:
        end = start + cfg.horizon * cfg.frame_skip
        ep_start = int(raw[start]["episode_index"])
        ep_end = int(raw[end]["episode_index"])
        assert ep_start == ep_end


def test_synthetic_build_datasets_split():
    cfg = DataConfig(
        source="synthetic",
        image_size=32,
        horizon=2,
        frame_skip=1,
        synthetic_episodes=6,
        synthetic_length=16,
        normalize_state_action=False,
    )
    train_ds, eval_ds, normalizer, info = build_datasets(cfg)
    assert len(train_ds) > 0 and len(eval_ds) > 0
    batch = train_ds[0]
    assert batch["images"].ndim == 5
    assert info["state_dim"] == 2
    assert normalizer.state_mean.shape == (2,)
    raw = SyntheticRobotDataset(episodes=2, length=8)
    assert len(raw) == 16


def test_augment_window_keeps_shape_and_range():
    images = torch.rand(3, 1, 3, 16, 16)
    out = augment_window(images)
    assert out.shape == images.shape
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
