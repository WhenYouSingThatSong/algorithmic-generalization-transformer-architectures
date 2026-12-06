"""Progress records and restartable snapshots for the four author-task runs."""
from argparse import Namespace
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch


class ExchangeLog:
    """Dose by round and by 100 optimizer updates, preserved across restarts."""
    def __init__(self, saved=None):
        saved = saved or {}
        self.total = Counter(saved.get("interventions", {}))
        self.rounds = defaultdict(Counter, {k: Counter(v) for k, v in saved.get("by_round", {}).items()})
        self.windows = defaultdict(Counter, {k: Counter(v) for k, v in saved.get("by_training_window", {}).items()})

    def add(self, step, boundary, counts):
        counts = dict(counts, batches=1, clean_batches=int(counts["applied"] == 0))
        self.total.update(counts)
        self.rounds[boundary].update(counts)
        self.windows[(step - 1) // 100 * 100 + 1].update(counts)

    def report(self):
        n = self.total["applied"]
        return dict(interventions=dict(self.total),
                    avg_remaining_rounds=self.total["remaining_rounds_sum"] / n if n else None,
                    by_round={k: dict(v) for k, v in self.rounds.items()},
                    by_training_window={k: dict(v) for k, v in self.windows.items()})


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def runtime(device):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        commit = None
        dirty = None
    gpu = torch.device(device).type == "cuda"
    return dict(commit=commit, tracked_files_modified=dirty, python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, device=str(device), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if gpu else None,
                cudnn=torch.backends.cudnn.version(), cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                threads=torch.get_num_threads(), matmul_precision=torch.get_float32_matmul_precision())


def write_json(path, data):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_weights(path, data):
    tmp = path.with_suffix(".pt.partial")
    torch.save(data, tmp)
    tmp.replace(path)


@contextmanager
def writer_lock(directory):
    # The OS releases the lock even if a preempted process cannot run cleanup.
    with (directory / ".writer.lock").open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another writer holds {directory}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another writer holds {directory}") from exc
        yield


@contextmanager
def recorded_run(cli, family):
    folder = cli.output
    resume = cli.command == "resume"
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    with writer_lock(folder):
        manifest_path = folder / "run.json"
        if resume:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["family"] != family:
                raise ValueError(f"Use the {manifest['family']} entry to resume this run.")
            device = cli.device or manifest["runtime"]["device"]
            args = Namespace(**manifest["arguments"], command="train", output=folder, device=device)
            if getattr(args, "data_dir", None):
                args.data_dir = Path(args.data_dir)
        else:
            args = cli
            settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                        if k not in ("command", "output", "device")}
            manifest = dict(format_version=1, family=family, created_utc=utc_now(),
                            arguments=settings, runtime=runtime(args.device))
            write_json(manifest_path, manifest)
        run = TrainingRun(folder, args, resume, manifest["runtime"] if not resume else runtime(args.device))
        yield args, run


class TrainingRun:
    def __init__(self, folder, args, resume, environment):
        self.folder = folder
        self.args = args
        self.environment = environment
        self.checkpoints = folder / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        latest = max(self.checkpoints.glob("step-*.pt"), default=None,
                     key=lambda p: int(p.stem.split("-")[1]))
        if resume and latest is None and any((folder / name).exists() for name in ("model.pt", "history.json")):
            raise FileNotFoundError("The run has recorded results, but its resumable checkpoints are missing.")
        self.saved = torch.load(latest, map_location="cpu", weights_only=True) if resume and latest else None
        self.history = self.saved["history"] if self.saved else []
        self.step = self.history[-1]["step"] if self.history else 0
        if resume and self.saved:
            # A stop between the snapshot rename and the derived reports is recoverable.
            write_json(folder / "history.json", self.history)
            if self.step == args.steps and not (folder / "model.pt").is_file():
                self.publish_model(self.saved)
        self.reset_window()

    def reset_window(self):
        self.started = time.monotonic()
        self.loss_sum = self.norm_sum = self.max_norm = 0.0
        self.window_updates = 0
        self.first_lr = None

    def observe(self, loss, norm, lr):
        if self.first_lr is None:
            self.first_lr = lr
        self.window_updates += 1
        self.loss_sum += loss
        self.norm_sum += norm
        self.max_norm = max(self.max_norm, norm)

    def due(self, step):
        return step % self.args.record_every == 0 or step == self.args.steps

    def restore(self, model, optimizer, scheduler, generators):
        if self.saved is None:
            return
        model.load_state_dict(self.saved["model"])
        state = self.saved["training_state"]
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        for name, generator in generators.items():
            generator.set_state(state["generators"][name])
        torch.set_rng_state(state["cpu_rng"])
        if torch.device(self.args.device).type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], self.args.device)

    def record(self, step, payload, model, optimizer, scheduler, generators, validate, **train_metrics):
        train_seconds = time.monotonic() - self.started
        device = torch.device(self.args.device)
        gpu = device.type == "cuda"
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if gpu else []
        was_training = model.training
        start_eval = time.monotonic()
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                model.eval()
                validation = validate()
        finally:
            model.train(was_training)
        snapshot = self.checkpoints / f"step-{step:08d}.pt"
        row = dict(step=step, checkpoint=snapshot.relative_to(self.folder).as_posix(),
                   examples_seen=step * self.args.batch_size,
                   window_start_step=step - self.window_updates + 1, updates=self.window_updates,
                   train_loss_mean=self.loss_sum / self.window_updates,
                   grad_norm_mean=self.norm_sum / self.window_updates, grad_norm_max=self.max_norm,
                   lr_first_update=self.first_lr, lr_next=optimizer.param_groups[0]["lr"],
                   train_seconds=train_seconds, validation_seconds=time.monotonic() - start_eval,
                   utc=utc_now(), runtime=self.environment, validation=validation, **train_metrics)
        self.history.append(row)
        payload["history"] = self.history
        state = dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                     generators={k: v.get_state() for k, v in generators.items()},
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if gpu else None)
        write_weights(snapshot, dict(payload, training_state=state))
        self.step = step
        write_json(self.folder / "history.json", self.history)
        if step == self.args.steps:
            self.publish_model(payload)
        print(json.dumps(row, allow_nan=False), file=sys.stderr, flush=True)
        self.reset_window()

    def publish_model(self, payload):
        write_weights(self.folder / "model.pt", {k: v for k, v in payload.items() if k != "training_state"})
