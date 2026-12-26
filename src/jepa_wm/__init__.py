"""Action-conditioned JEPA-style latent world models for LeRobot datasets."""

from jepa_wm.config import ExperimentConfig, load_config
from jepa_wm.models.jepa import JEPAWorldModel

__version__ = "0.1.0"
__all__ = ["ExperimentConfig", "JEPAWorldModel", "load_config", "__version__"]
