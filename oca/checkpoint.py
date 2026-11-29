"""Publish and recover complete training checkpoints."""
import json
import os
from pathlib import Path
import shutil

from .provenance import atomic_json


STATE = "training_state.pt"
COMPLETE = "COMPLETE.json"


def resume_checkpoint(root: Path, identity: str, resume: bool) -> tuple[Path | None, int]:
    dirs = [p for p in root.glob("step_*") if p.is_dir() and p.name.removeprefix("step_").isdecimal()]
    if not dirs:
        return None, 0
    if not resume:
        raise ValueError("This output directory already has checkpoint data. Use a fresh --out-dir with --no-resume.")
    complete = [p for p in dirs if (p / COMPLETE).is_file()]
    if not complete:
        if (root / "latest_optim.pt").exists() or not (root.parent / "run_manifest.json").is_file():
            raise ValueError("No complete resumable checkpoint. To use a legacy adapter, use --init-lora with a fresh --out-dir.")
        return None, 0
    latest = max(complete, key=lambda p: int(p.name.removeprefix("step_")))
    step = int(latest.name.removeprefix("step_"))
    marker = json.loads((latest / COMPLETE).read_text(encoding="utf-8"))
    if marker != {"step": step, "fingerprint": identity}:
        raise ValueError(f"Checkpoint {latest} does not match this run configuration.")
    for name in (STATE, "adapter_config.json", "adapter_model.safetensors", "step_metrics.json"):
        if not (latest / name).is_file():
            raise ValueError(f"Complete checkpoint {latest} is missing {name}")
    return latest, step


def publish_checkpoint(path: Path, step: int, identity: str, metrics: dict, backup: Path | None = None) -> None:
    atomic_json(path / "step_metrics.json", metrics)
    marker = {"step": step, "fingerprint": identity}
    for name in (STATE, "adapter_config.json", "adapter_model.safetensors"):
        with (path / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    atomic_json(path / COMPLETE, marker)
    if backup is not None:
        backup.mkdir(parents=True, exist_ok=True)
        (backup / COMPLETE).unlink(missing_ok=True)
        for name in (STATE, "adapter_config.json", "adapter_model.safetensors", "step_metrics.json"):
            shutil.copy2(path / name, backup / name)
        atomic_json(backup / COMPLETE, marker)
    for latest in (path, backup):
        if latest is not None:
            for old in latest.parent.glob("step_*/" + STATE):
                n = old.parent.name.removeprefix("step_")
                if n.isdecimal() and int(n) < step and (old.parent / COMPLETE).is_file():
                    old.unlink(missing_ok=True)
