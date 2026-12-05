"""Clean sequential composition tasks from Beyond the Training Horizon."""

from . import fsc, kg, polynomial

PRESETS = {name: (task.build, args) for task in (polynomial, fsc, kg) for name, args in task.PRESETS.items()}


def make_world(preset, seed):
    build, args = PRESETS[preset]
    return build(*args, seed=seed)
