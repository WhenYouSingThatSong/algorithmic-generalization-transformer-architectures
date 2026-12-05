"""Polynomial iteration with nonzero multipliers and a shared integer alphabet."""
import torch

from ..tasks import World

PRESETS = {f"poly-{m}": (m,) for m in (11, 19, 25, 29, 30, 35, 40, 50)}


def build(modulus, *, seed):
    multipliers = torch.arange(1, modulus)
    transitions = (torch.arange(modulus)[:, None] * multipliers + 1) % modulus
    return World(transitions, torch.arange(modulus - 1).repeat(modulus, 1), operator_offset=1)
