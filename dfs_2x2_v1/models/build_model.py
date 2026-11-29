"""Construct a DFS model for a group from the shared YAML config."""
import sys
from pathlib import Path
from typing import Dict

import yaml

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Path = EXPERIMENT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
from Simtransformer.simtransformer.model_base import TransformerEncoder  # noqa: E402
from Simtransformer.simtransformer.utils import EasyDict  # noqa: E402

from dfs_looped_model import GROUPS, DfsLoopedModel, FeedbackOptions  # noqa: E402

MODEL_CONFIG_PATH: Path = EXPERIMENT_ROOT / 'configs/model_config.yaml'


def load_model_config(path: Path = MODEL_CONFIG_PATH) -> Dict[str, object]:
    return yaml.safe_load(path.read_text())


def build_model(group_name: str, options: FeedbackOptions = FeedbackOptions(),
                config: Dict[str, object] = None) -> DfsLoopedModel:
    config = config or load_model_config()
    encoder: TransformerEncoder = TransformerEncoder(EasyDict(config))
    return DfsLoopedModel(GROUPS[group_name], encoder, int(config['hidden_size']), options)
