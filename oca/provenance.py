"""Stable run identities and atomic JSON writes for training and evaluation."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from .harnesses import get_harness
from .paths import resolve_model_path


def atomic_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


@contextmanager
def output_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".oca-run.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another run is already writing to {root}") from exc
        yield


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tree_fingerprint(root: Path, *, follow_file_links: bool = False, exclude: set[str] | None = None) -> str:
    excluded = {".git", ".cache", "__pycache__", ".pytest_cache", *(exclude or ())}
    files = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in excluded]
        for name in names:
            if name in excluded:
                continue
            path = Path(directory) / name
            if path.is_symlink() and not follow_file_links:
                digest = ["symlink", os.readlink(path)]
            elif path.is_file():
                with path.open("rb") as stream:
                    digest = ["file", hashlib.file_digest(stream, "sha256").hexdigest(), bool(path.stat().st_mode & 0o111)]
            else:
                continue
            files.append([path.relative_to(root).as_posix(), digest])
    if not files:
        raise ValueError(f"No input files in {root}")
    return fingerprint(sorted(files))


_NON_EXEC_MODULES = {
    "plots.py", "merge.py", "compare_suites.py", "audit_trajectories.py",
    "verl_bridge", "gen_tasks.py", "gen_repo_tasks.py", "clean_data.py",
    "validate.py", "build_ood_oss.py", "profile_step.py", "adversarial.py",
}


def model_revision(cfg: dict) -> str | None:
    return os.environ.get("OCA_MODEL_REVISION") or cfg["model"].get("revision")


def model_identity(cfg: dict) -> dict:
    ref = resolve_model_path(cfg)
    path = Path(ref)
    if path.is_dir():
        return {"local_sha256": tree_fingerprint(path, follow_file_links=True)}
    revision = model_revision(cfg)
    if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Set OCA_MODEL_REVISION to the 40-character model commit, or set OCA_MODEL_PATH to a local snapshot")
    return {"repo": ref, "revision": revision}


def adapter_fingerprint(path: Path) -> str:
    names = ["adapter_config.json", "adapter_model.safetensors"]
    if not (path / names[1]).is_file():
        names[1] = "adapter_model.bin"
    files = {}
    for name in names:
        with (path / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprint(files)


def task_identities(tasks) -> list[dict]:
    graders = {}
    for directory in {task.venv_dir for task in tasks if task.venv_dir}:
        root = Path(directory)
        python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            raise ValueError(f"Task grader Python is missing: {python}. Rebuild the benchmark environment.")
        metadata = [*root.glob("lib/python*/site-packages/*.dist-info/METADATA"),
                    *root.glob("Lib/site-packages/*.dist-info/METADATA")]
        with python.open("rb") as stream:
            binary = hashlib.file_digest(stream, "sha256").hexdigest()
        identity = {"python": binary, "packages": sorted(path.parent.name for path in metadata)}
        if (root / "pyvenv.cfg").is_file():
            identity["config"] = (root / "pyvenv.cfg").read_text(encoding="utf-8")
        graders[directory] = fingerprint(identity)
    return [
        {"id": task.id, "split": task.split, "kind": task.kind, "source": task.source, "domain": task.domain,
         "workspace_sha256": tree_fingerprint(task.task_dir), "grader_sha256": tree_fingerprint(task.grader_dir),
         "venv": task.venv_dir, "venv_sha256": graders.get(task.venv_dir)}
        for task in tasks
    ]


def _probe_harness_version(name: str, command: str) -> str:
    cmd_path = Path(command)
    if not cmd_path.is_file():
        raise ValueError(f"{name} executable not found: {command!r}")
    if name == "mini_swe":
        # mini-swe-agent v2.0.0 registers a Typer CLI without a `--version` flag.
        # Prefer querying the launcher's own Python interpreter (shebang) so version binds to the actual binary.
        try:
            with cmd_path.open("rb") as launcher:
                first_line = launcher.readline(4096).decode("utf-8", errors="replace")
        except OSError:
            first_line = ""
        if first_line.startswith("#!") and "python" in first_line.lower():
            shebang_parts = first_line[2:].strip().split()
            py_cmd = shebang_parts if shebang_parts else []
            if py_cmd:
                probe = subprocess.run(
                    [*py_cmd, "-c", "from importlib.metadata import version; print(version('mini-swe-agent'))"],
                    capture_output=True, text=True, timeout=15,
                )
                if probe.returncode == 0 and probe.stdout.strip():
                    return probe.stdout.strip()
                raise ValueError(f"Cannot determine mini-swe-agent version using launcher {command!r}")
        try:
            return version("mini-swe-agent")
        except PackageNotFoundError as exc:
            raise ValueError("mini-swe-agent package metadata is missing; install mini-swe-agent first") from exc
    result = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=15, check=True)
    return (result.stdout or result.stderr).strip()


def runtime_identity(cfg: dict, harness_names: list[str]) -> dict:
    packages = {}
    for name in ("torch", "vllm", "transformers", "peft", "accelerate", "numpy", "aiohttp", "flash-linear-attention",
                 "pytest", "mini-swe-agent"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    harnesses = {}
    for name in harness_names:
        binary = get_harness(name).resolve_bin(cfg)
        command = shutil.which(binary) or binary
        reported = _probe_harness_version(name, command)
        expected = str(cfg.get(name, {}).get("version", ""))
        if expected and not re.search(rf"(?<![\d.]){re.escape(expected)}(?![\d.])", reported):
            raise ValueError(f"{name} version {expected} is required, found {reported!r}")
        cmd_path = Path(command)
        digest = None
        if cmd_path.is_file():
            with cmd_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        harnesses[name] = {
            "binary": str(cmd_path.resolve()) if cmd_path.exists() else command,
            "version": reported,
            "sha256": digest,
        }
    gpu = []
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            gpu = []
    return {"python": sys.version.split()[0], "packages": packages, "harnesses": harnesses, "gpu": gpu,
            "code_sha256": tree_fingerprint(Path(__file__).parent, exclude=_NON_EXEC_MODULES)}


def engine_identity(
    cfg: dict,
    model: dict,
    runtime: dict,
    *,
    role: str = "train",
    enable_sleep_mode: bool | None = None,
    lora_mode: str = "runtime",
    static_loras: dict[str, str] | None = None,
    enable_lora: bool | None = None,
) -> dict:
    train = cfg["train"]
    sleep_on = (role == "train") if enable_sleep_mode is None else bool(enable_sleep_mode)
    lora_on = True if enable_lora is None else bool(enable_lora)
    return {
        "role": role,
        "enable_sleep_mode": sleep_on,
        "enable_lora": lora_on,
        "lora_mode": lora_mode,
        "static_loras": dict(sorted((static_loras or {}).items())),
        "model": model, "served_name": cfg["model"]["served_name"],
        "tool_parser": cfg["model"].get("tool_call_parser", "qwen3_coder"),
        "context": cfg["rollout"]["max_context_tokens"],
        "memory_utilization": train["vllm_gpu_memory_utilization"],
        "max_seqs": train.get("vllm_max_num_seqs", 64),
        "max_batched_tokens": train.get("vllm_max_num_batched_tokens", 16384),
        "max_lora_rank": max(64, train.get("max_lora_rank", 64), train["rank"]),
        "vllm": runtime["packages"]["vllm"], "gpu": runtime["gpu"],
    }
