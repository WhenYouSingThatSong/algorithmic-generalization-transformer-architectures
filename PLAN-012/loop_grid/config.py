from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TaskConfig:
    depth: int
    layer_width: int
    source_max: int
    edge_max: int
    hold_rounds: int

    @property
    def slots(self):
        return (self.depth + 1) * self.layer_width

    @property
    def rounds(self):
        return self.depth + self.hold_rounds

    @property
    def empty(self):
        return self.source_max + self.depth * self.edge_max + 1


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    dropout: float
    continuous_carry_size: int | str
    continuous_gradient: str


@dataclass(frozen=True)
class CorruptionConfig:
    after_round: int | str
    slot_rate: float
    scope: str


@dataclass(frozen=True)
class TrainingConfig:
    discrete_feedback: str
    supervision: str
    steps: int
    batch_size: int
    learning_rate: float
    seed: int
    eval_batches: int


@dataclass(frozen=True)
class Config:
    task: TaskConfig
    model: ModelConfig
    corruption: CorruptionConfig
    training: TrainingConfig

    @classmethod
    def from_dict(cls, data):
        cfg = cls(**{name: section(**data[name]) for name, section in (
            ("task", TaskConfig), ("model", ModelConfig),
            ("corruption", CorruptionConfig), ("training", TrainingConfig),
        )})
        cfg.validate()
        return cfg

    def validate(self):
        t, m, c, tr = self.task, self.model, self.corruption, self.training
        if t.layer_width < 2 or t.depth < 1 or min(t.source_max, t.edge_max, t.hold_rounds) < 0:
            raise ValueError("Need width >= 2, depth >= 1, and nonnegative value bounds and hold_rounds.")
        if t.rounds < 2 or t.empty < 2:
            raise ValueError("The grid requires at least two rounds and two possible numeric values.")
        if min(m.hidden_size, m.num_layers, m.num_heads) < 1 or m.hidden_size % m.num_heads:
            raise ValueError("Use positive model sizes with hidden_size divisible by num_heads.")
        if not 0 <= m.dropout < 1 or m.continuous_gradient not in ("full", "detach"):
            raise ValueError("Invalid dropout or continuous_gradient.")
        k = m.continuous_carry_size
        if k != "full" and not (type(k) is int and 1 <= k <= m.hidden_size):
            raise ValueError("continuous_carry_size must be full or between 1 and hidden_size.")
        if c.after_round != "random" and not (type(c.after_round) is int and 1 <= c.after_round < t.rounds):
            raise ValueError("after_round must be random or a boundary before the final round.")
        if c.scope not in ("resolved", "frontier") or not 0 <= c.slot_rate <= 1:
            raise ValueError("Invalid corruption scope or slot_rate.")
        if c.scope == "frontier" and c.after_round != "random" and c.after_round > t.depth:
            raise ValueError("No new frontier in a hold round.")
        if tr.supervision not in ("all", "resolved"):
            raise ValueError("supervision must be all or resolved.")
        if tr.discrete_feedback not in ("predicted", "teacher_forced"):
            raise ValueError("discrete_feedback must be predicted or teacher_forced.")
        if tr.batch_size < 2 or min(tr.steps, tr.eval_batches, tr.learning_rate) <= 0:
            raise ValueError("Need batch_size >= 2 for donors and positive training/evaluation budgets.")


def load_config(path):
    return Config.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
