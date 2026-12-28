from pathlib import Path

from jepa_wm.config import load_config
from jepa_wm.evaluate import evaluate
from jepa_wm.train import train


def test_cpu_smoke_train_and_eval(tmp_path: Path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke_cpu.yaml")
    cfg.train.steps = 8
    cfg.train.ckpt_every = 4
    cfg.train.log_every = 4
    cfg.train.checkpoint_dir = str(tmp_path / "ckpt")
    cfg.train.log_dir = str(tmp_path / "logs")
    cfg.eval.output_dir = str(tmp_path / "eval")
    cfg.eval.planning = False
    summary = train(cfg)
    assert summary["steps"] == 8
    assert "action_gain" in summary
    assert "action_gain_by_horizon" in summary
    assert len(summary["action_gain_by_horizon"]) == cfg.data.horizon
    assert (tmp_path / "ckpt" / "last.pt").exists()
    report = evaluate(cfg)
    assert "horizon_mse" in report
    assert "action_gain" in report
    assert len(report["action_gain"]) == cfg.data.horizon
    assert "shuffled_action" in report["horizon_mse"]
    assert (tmp_path / "eval" / "metrics.json").exists()
    assert (tmp_path / "eval" / "horizon_error.png").exists()
    assert (tmp_path / "eval" / "latent_pca.png").exists()
