"""Build the shared DfsLoopedModel from a contract config; weights are always freshly initialized."""
from typing import Any, Dict

from Simtransformer.simtransformer.model_base import TransformerEncoder
from Simtransformer.simtransformer.utils import EasyDict

from dfs_looped_model import GROUPS, DfsLoopedModel, FeedbackOptions

LATENT_IS_CONTINUOUS: Dict[str, bool] = {'discrete': False, 'continuous': True}


def build_model(config: Dict[str, Any]) -> DfsLoopedModel:
    group = GROUPS[config['group']]
    if group.is_continuous != LATENT_IS_CONTINUOUS[config['latent']] or group.has_self_correction != bool(config['self_correction']):
        raise ValueError(f'group spec {group} does not match config factors')
    backbone: Dict[str, Any] = dict(config['backbone'])
    return DfsLoopedModel(group, TransformerEncoder(EasyDict(backbone)), int(backbone['hidden_size']), FeedbackOptions())
