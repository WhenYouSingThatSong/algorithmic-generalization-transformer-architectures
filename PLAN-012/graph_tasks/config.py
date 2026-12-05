from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .coloring import Coloring
from .model import ModelConfig
from .path import WeightedPath


@dataclass(frozen=True)
class Config:
    task: WeightedPath | Coloring
    model: ModelConfig
    size: int
    rounds: int
    steps: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    seed: int = 17
    eval_batches: int = 4
    swap_probability: float = 0.5
    swap_after_round: int | None = None
    error_mode: str = "any"
    require_clean_donor: bool = False
    cross_slot_pool: bool = False
    swap_mode: str = "semantic_swap"
    noise_scale: float = 1.0

    def validate(self):
        self.task.validate(self.size)
        self.model.validate()
        if self.swap_mode not in ("semantic_swap", "same_readout_swap", "gaussian_noise"):
            raise ValueError("Unknown swap_mode")
        if self.error_mode not in ("any", "below_optimal", "underestimate", "overestimate"):
            raise ValueError("Unknown error_mode")
        if self.error_mode != "any" and (self.task.kind != "path" or self.swap_mode == "same_readout_swap"):
            raise ValueError("Distance error filters apply to path semantic candidates only.")
        if not 0 <= self.noise_scale < float("inf"):
            raise ValueError("noise_scale must be finite and nonnegative")
        if min(self.rounds, self.steps, self.eval_batches, self.batch_size) < 1:
            raise ValueError("Round, step and batch budgets must be positive.")
        if not 0 <= self.swap_probability <= 1 or self.learning_rate <= 0:
            raise ValueError("Invalid swap_probability or learning_rate.")
        if self.swap_after_round is not None and not 1 <= self.swap_after_round < self.rounds:
            raise ValueError("swap_after_round must precede the last training round.")

    def as_dict(self):
        data = asdict(self)
        data["task"]["kind"] = self.task.kind
        return data

    @classmethod
    def from_dict(cls, data):
        opts = dict(data)
        task_opts = dict(opts.pop("task"))
        kind = task_opts.pop("kind")
        tasks = {"path": WeightedPath, "coloring": Coloring}
        if kind not in tasks:
            raise ValueError(f"Unknown graph task: {kind}")
        cfg = cls(task=tasks[kind](**task_opts), model=ModelConfig(**opts.pop("model", {})), **opts)
        cfg.validate()
        return cfg


def read_config(path):
    return Config.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
