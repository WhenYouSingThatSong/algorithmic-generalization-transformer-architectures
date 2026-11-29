"""Helpers shared by evaluation entry points."""
import json
from pathlib import Path
from typing import Any
import torch
from models.looped_bfs import LoopedBFS, build_model


def load_run(run: Path, device: torch.device) -> tuple[LoopedBFS, dict[str, Any]]:
    saved = torch.load(run/'last.pt', map_location=device, weights_only=False)
    model = build_model(saved['config']).to(device)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), saved['config']


def write_new(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
