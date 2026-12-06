"""Clean sequential composition tasks from Beyond the Training Horizon."""

from . import fsc, kg, polynomial

PRESETS = {name: (task.build, args) for task in (polynomial, fsc, kg) for name, args in task.PRESETS.items()}


def make_world(preset, seed, source="plan012"):
    build, args = PRESETS[preset]
    if source == "authors" and build is kg.build:
        from .author_sources import kohli_world
        return kohli_world(*args, seed=seed)
    world = build(*args, seed=seed)
    if source == "authors":
        world.source = "pal" if build is polynomial.build else "beyond-fsc-spec"
    return world
