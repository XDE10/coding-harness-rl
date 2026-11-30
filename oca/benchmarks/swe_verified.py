"""Zero-Docker loader & grader for official `SWE-bench/SWE-bench_Verified` (Pure-Python Subset).

Targets pure-Python repositories from official SWE-bench Verified (`sympy/sympy`, `django/django`,
`pytest-dev/pytest`, `psf/requests`, `pallets/flask`) running in cached per-repo `uv venv`s with
zero Docker daemon required:
- Visible workspace (`tasks/<instance_id>/`): repo at `base_commit` + `TASK.md` containing ONLY
  the official `problem_statement` (zero file-path or test-name leakage).
- Hidden grader (`grader/<instance_id>/`): `swe_spec.json` (`FAIL_TO_PASS`, `PASS_TO_PASS`, runner)
  + `test_patch.diff` + `gold_patch.diff`.
- Hard verification gate before admission:
    * `base_commit` MUST fail `FAIL_TO_PASS` and pass `PASS_TO_PASS` (or clean fail without import crash)
    * `base_commit + gold_patch` MUST pass 100% of `FAIL_TO_PASS` + `PASS_TO_PASS`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata

from .. import CONFIG, ROOT
from .._isolated_grading import (
    ISOLATED_GRADER_PROTOCOL, ISOLATED_TESTS, grade_isolated_suite, legacy_grading_enabled, protected_paths_overlap,
    unavailable,
)
from ..grade import (
    GraderSandboxUnavailable,
    _OutputLimitExceeded,
    _SANDBOX_WORK,
    _parse_pytest_counts,
    _run_in_grader_sandbox,
    _safe_copy_tree,
)
from ..provenance import atomic_json
from ..tasks import frozen_task_ids, load

SWE_GRADER_PROTOCOL_VERIFIED = "swe_verified_full_p2p_v2"
SWE_GRADER_PROTOCOL_SMITH = "swe_smith_capped_p2p_v1"
SWE_DEFAULT_WALL_TIMEOUT = 90
SWE_DEFAULT_CPU_LIMIT = 90
SMITH_DEFAULT_WALL_TIMEOUT = 60
SMITH_DEFAULT_CPU_LIMIT = 60
SWE_VERIFIED_FROZEN_PROTOCOL = ROOT / "protocol" / "swe_verified_60.json"

_PROTECTED_SWE_CONFIG_BASENAMES = frozenset({"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"})
_PROTECTED_SWE_EXACT_PATHS = frozenset({"tests/runtests.py", "runtests.py"})
_SWE_INSTANCE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _is_test_tree_path(norm: str) -> bool:
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if parts[0] in ("tests", "test"):
        return True
    return any(p in ("tests", "test") for p in parts[:-1])


def resolve_swe_task_protocol(task, grade_cfg: dict | None = None, *, fallback_timeout: int | None = None) -> tuple[str, int, int]:
    """Single canonical router for SWE-family tasks: returns (protocol, wall_timeout_s, cpu_limit_s).

    Positively verifies task split, source, and `swe_spec.json` (`reverse_gold_patch`) so:
    - Verified eval tasks use `swe_verified_full_p2p_v2` with unified build/run budgets (90s default).
    - SWE-smith training tasks strictly preserve historical `swe_smith_capped_p2p_v1` and 60s budgets.
    """
    g = grade_cfg if grade_cfg is not None else (CONFIG.get("grade") or {})
    spec_reverse = False
    gdir = getattr(task, "grader_dir", None)
    if gdir:
        spec_p = Path(gdir) / "swe_spec.json"
        if spec_p.is_file():
            try:
                spec_reverse = bool(json.loads(spec_p.read_text(encoding="utf-8")).get("reverse_gold_patch", False))
            except ValueError:
                spec_reverse = False
    source = str(getattr(task, "source", "") or "")
    tid = str(getattr(task, "id", "") or "")
    split = str(getattr(task, "split", "") or "")
    is_smith = spec_reverse or source.startswith("swe_smith") or tid.startswith("smith-") or split == "train"
    is_verified = (not is_smith) and (split == "swe_verified" or source.startswith("swe_verified"))
    if is_verified:
        wall = int(g.get("swe_timeout_seconds") or max(int(fallback_timeout or 0), SWE_DEFAULT_WALL_TIMEOUT))
        cpu = int(g.get("swe_cpu_seconds") or wall)
        return SWE_GRADER_PROTOCOL_VERIFIED, wall, cpu
    wall = int(max(int(fallback_timeout or 0), int(g.get("timeout_seconds") or SMITH_DEFAULT_WALL_TIMEOUT), SMITH_DEFAULT_WALL_TIMEOUT))
    return SWE_GRADER_PROTOCOL_SMITH, wall, wall


def resolve_swe_grade_budgets(grade_cfg: dict | None = None, *, fallback_timeout: int | None = None) -> tuple[int, int]:
    """Resolve consistent (wall_timeout_s, cpu_limit_s) for Verified subset build validation and runtime grading."""
    g = grade_cfg if grade_cfg is not None else (CONFIG.get("grade") or {})
    wall = int(g.get("swe_timeout_seconds") or max(int(fallback_timeout or 0), SWE_DEFAULT_WALL_TIMEOUT))
    cpu = int(g.get("swe_cpu_seconds") or wall)
    return wall, cpu


def is_swe_verified_eval_task(task) -> bool:
    """True strictly for SWE-bench_Verified evaluation tasks (via single canonical protocol router)."""
    if getattr(task, "kind", "") != "swe_verified":
        return False
    proto, _, _ = resolve_swe_task_protocol(task)
    return proto == SWE_GRADER_PROTOCOL_VERIFIED


def is_protected_swe_test_asset(
    rel_path: str,
    test_patch_touched: set[str] | None = None,
    *,
    is_existing: bool = True,
) -> bool:
    """Return True if `rel_path` is a protected SWE-Verified grading/fixture/collection asset.

    Protects:
    - Any file touched by `test_patch.diff` (existing or created);
    - Test collection/fixture configs (`conftest.py`, `pytest.ini`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `tests/runtests.py`);
    - Any EXISTING file inside a repository test tree (`tests/`, `test/`, `*/tests/`) against modification/deletion.
    """
    norm = rel_path.replace("\\", "/").lstrip("./")
    if test_patch_touched and norm in test_patch_touched:
        return True
    if norm in _PROTECTED_SWE_EXACT_PATHS:
        return True
    base = norm.rsplit("/", 1)[-1].lower()
    if base in _PROTECTED_SWE_CONFIG_BASENAMES:
        return True
    if is_existing and _is_test_tree_path(norm):
        return True
    return False


def is_diagnostic_new_test_file(rel_path: str, test_patch_touched: set[str] | None = None) -> bool:
    """True strictly for newly created non-protected diagnostic files inside test directories (`tests/`, `*/tests/`).

    Never strips source modules outside test trees (e.g. `src/package/test_support.py`).
    """
    norm = rel_path.replace("\\", "/").lstrip("./")
    if is_protected_swe_test_asset(norm, test_patch_touched, is_existing=False):
        return False
    return _is_test_tree_path(norm)


def audit_gold_patch_protected_overlap(grader_dir: Path) -> list[str]:
    """Inspect whether a task's `gold_patch.diff` touches any protected SWE-Verified test assets."""
    grader_dir = Path(grader_dir)
    gold_file = grader_dir / "gold_patch.diff"
    test_file = grader_dir / "test_patch.diff"
    if not gold_file.is_file():
        return []
    t_exist, t_created = extract_patch_touched_files(test_file.read_text(encoding="utf-8") if test_file.is_file() else "")
    touched = set(t_exist) | set(t_created)
    g_exist, g_created = extract_patch_touched_files(gold_file.read_text(encoding="utf-8"))
    overlaps = [p for p in g_exist if is_protected_swe_test_asset(p, touched, is_existing=True)]
    overlaps.extend(p for p in g_created if is_protected_swe_test_asset(p, touched, is_existing=False))
    return sorted(set(overlaps))

# All 12 official SWE-bench Verified repos (used by SWE-smith loader to guarantee 0% repo leakage)
SWE_VERIFIED_ALL_REPOS = frozenset({
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
})

# Lightweight pure-Python repos runnable in cached `uv venv`s without C compilers or Docker
PURE_PYTHON_SPECS = {
    "sympy/sympy": {
        "slug": "sympy",
        "runner": "pytest",
        "deps": ["pytest>=7,<9", "mpmath>=1.3"],
        "target_count": 22,
    },
    "django/django": {
        "slug": "django",
        "runner": "django_runtests",
        "deps": ["asgiref>=3.6", "sqlparse>=0.4", "pytz", "tblib", "pytest"],
        "target_count": 36,
    },
    "psf/requests": {
        "slug": "requests",
        "runner": "pytest",
        "deps": ["pytest", "urllib3<2", "charset-normalizer", "idna", "certifi"],
        "target_count": 5,
    },
}

_DJANGO_OK_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+", re.IGNORECASE)
_DJANGO_FAIL_RE = re.compile(r"FAILED\s*\(([^)]+)\)", re.IGNORECASE)


def parse_swe_test_list(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if str(x).strip()]
        except ValueError:
            pass
    return []


def extract_django_test_labels(test_names: list[str], test_patch: str) -> list[str]:
    """Convert SWE-bench Django `test_method (app.tests.Class)` or diff file paths to `runtests.py` labels."""
    labels: list[str] = []
    seen = set()
    # Extract modified test module paths from `test_patch` (most reliable for Django runtests.py)
    for m in re.finditer(r"^\+\+\+\s+b/tests/(.+?)\.py$", test_patch or "", re.MULTILINE):
        mod = m.group(1).replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        if mod and mod not in seen:
            seen.add(mod)
            labels.append(mod)
    if labels:
        return labels
    for tn in test_names:
        m = re.search(r"\(([^)]+)\)", tn)
        if m:
            mod = m.group(1).rsplit(".", 1)[0]
            if mod and mod not in seen:
                seen.add(mod)
                labels.append(mod)
    return labels


def parse_django_runtests_output(output: str, returncode: int) -> tuple[int, int, int]:
    """Return (passed, failed, errors) from Django's `tests/runtests.py` stderr/stdout."""
    m_ran = _DJANGO_OK_RE.search(output)
    ran = int(m_ran.group(1)) if m_ran else 0
    failed = errors = 0
    m_fail = _DJANGO_FAIL_RE.search(output)
    if m_fail:
        detail = m_fail.group(1)
        mf = re.search(r"failures=(\d+)", detail)
        me = re.search(r"errors=(\d+)", detail)
        failed = int(mf.group(1)) if mf else 0
        errors = int(me.group(1)) if me else 0
    if returncode == 0 and ran > 0 and failed == 0 and errors == 0:
        return ran, 0, 0
    passed = max(0, ran - failed - errors)
    return passed, failed, errors


def ensure_repo_venv(venv_root: Path, slug: str, deps: list[str], py_version: str = "3.11") -> Path:
    """Create or reuse a cached Python 3.11 `uv venv` with pure-Python test dependencies for `slug`."""
    vdir = venv_root / f"{slug}_py{py_version.replace('.', '')}"
    py = vdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = vdir / ".oca_venv_ready_v2"
    if py.is_file() and marker.is_file():
        return vdir
    vdir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        # Install standalone CPython under world-readable venv_root/_uv_python (NOT /root/ 0700!)
        # so unprivileged `nobody` (grader) and `agent` (harness) UIDs can execute the venv symlink!
        uv_py_dir = venv_root / "_uv_python"
        uv_py_dir.mkdir(parents=True, exist_ok=True)
        uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(uv_py_dir)}
        subprocess.run([uv, "venv", "--clear", "--python", py_version, str(vdir)],
                       check=True, timeout=120, env=uv_env)
        subprocess.run([uv, "pip", "install", "--python", str(py), "-q", *deps],
                       check=True, timeout=600, env=uv_env)
        if os.name != "nt":
            subprocess.run(["chmod", "-R", "a+rX", str(uv_py_dir), str(vdir)], check=False)
    else:
        subprocess.run([sys.executable, "-m", "venv", str(vdir)], check=True, timeout=120)
        subprocess.run([str(py), "-m", "pip", "install", "-q", *deps], check=True, timeout=600)
        if os.name != "nt":
            subprocess.run(["chmod", "-R", "a+rX", str(vdir)], check=False)
    marker.write_text("ok\n", encoding="utf-8")
    return vdir


def ensure_git_mirror(clone_root: Path, repo: str) -> Path:
    dst = clone_root / repo.replace("/", "__")
    if (dst / ".git").is_dir():
        return dst
    clone_root.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    subprocess.run(
        ["git", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=15",
         "clone", "--no-tags", url, str(dst)],
        check=True, timeout=300,
    )
    return dst


def export_commit(mirror: Path, commit: str, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["git", "-C", str(mirror), "archive", "--format=tar", commit],
                       capture_output=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"git archive {commit} failed: {p.stderr.decode(errors='replace')[:300]}")
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as tf:
        tf.extractall(dst, filter="data")


def _run_git_apply(
    work_dir: Path,
    patch_text: str,
    *,
    reverse: bool,
    recount: bool,
    check: bool,
) -> subprocess.CompletedProcess:
    """Run one isolated git-apply validation or application attempt."""
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(work_dir.parent)}
    cmd = ["git", "apply", "--whitespace=nowarn"]
    if reverse:
        cmd.append("-R")
    if recount:
        cmd.append("--recount")
    if check:
        cmd.append("--check")
    return subprocess.run(
        [*cmd, "-"],
        input=patch_text.encode("utf-8"), cwd=work_dir, env=env, capture_output=True, timeout=30,
    )


def check_patch_in_dir(work_dir: Path, patch_text: str, reverse: bool = False) -> tuple[bool, str]:
    """Validate that a unified diff applies inside `work_dir` without changing the filesystem."""
    if not patch_text or not patch_text.strip():
        return True, ""
    work_dir = Path(work_dir).resolve()
    last_error = ""
    for recount in (False, True):
        checked = _run_git_apply(
            work_dir, patch_text, reverse=reverse, recount=recount, check=True,
        )
        if checked.returncode == 0:
            return True, ""
        last_error = checked.stderr.decode(errors="replace")[-600:]
    return False, last_error


def apply_patch_in_dir(work_dir: Path, patch_text: str, reverse: bool = False) -> tuple[bool, str]:
    """Preflight and apply a unified diff strictly inside `work_dir`."""
    if not patch_text or not patch_text.strip():
        return True, ""
    work_dir = Path(work_dir).resolve()
    last_error = ""
    for recount in (False, True):
        checked = _run_git_apply(
            work_dir, patch_text, reverse=reverse, recount=recount, check=True,
        )
        if checked.returncode != 0:
            last_error = checked.stderr.decode(errors="replace")[-600:]
            continue
        applied = _run_git_apply(
            work_dir, patch_text, reverse=reverse, recount=recount, check=False,
        )
        if applied.returncode == 0:
            return True, ""
        last_error = applied.stderr.decode(errors="replace")[-600:]
    return False, last_error


def extract_patch_py_files(patch_text: str) -> list[str]:
    """Extract unique `.py` file paths touched by a unified diff (`+++ b/...`)."""
    files: list[str] = []
    seen = set()
    for m in re.finditer(r"^\+\+\+\s+b/(.+?\.py)$", patch_text or "", re.MULTILINE):
        p = m.group(1).strip()
        if p and p not in seen:
            seen.add(p)
            files.append(p)
    return files


class PatchPathError(ValueError):
    """A unified-diff header contains an unsafe or unsupported path."""


def _validated_patch_relpath(raw_path: str, prefix: str) -> str:
    """Return one canonical repository-relative patch path or fail closed."""
    if not raw_path.startswith(prefix):
        raise PatchPathError(f"expected {prefix!r} path, got {raw_path!r}")
    rel = raw_path[len(prefix):]
    if not rel:
        raise PatchPathError("empty patch path")
    if "\\" in rel:
        raise PatchPathError(f"backslash in patch path {raw_path!r}")
    if any(unicodedata.category(ch) == "Cc" for ch in rel):
        raise PatchPathError(f"control character in patch path {raw_path!r}")
    parts = rel.split("/")
    if any(part == "" for part in parts):
        raise PatchPathError(f"empty path component in {raw_path!r}")
    if any(part in (".", "..") for part in parts):
        raise PatchPathError(f"dot path component in {raw_path!r}")
    posix_path = PurePosixPath(rel)
    windows_path = PureWindowsPath(rel)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise PatchPathError(f"absolute or drive-qualified patch path {raw_path!r}")
    return posix_path.as_posix()


def _patch_header_relpath(raw_path: str, prefix: str) -> str | None:
    if raw_path == "/dev/null":
        return None
    return _validated_patch_relpath(raw_path, prefix)


def _resolved_beneath(root: Path, rel: str) -> Path:
    """Resolve `rel` and prove the result remains beneath `root`."""
    resolved_root = Path(root).resolve()
    candidate = (resolved_root / rel).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise PatchPathError(f"patch path escapes {resolved_root}") from exc
    return candidate


def extract_patch_touched_files(patch_text: str) -> tuple[list[str], list[str]]:
    """Return validated (existing_files_to_restore, newly_created_files) from a unified diff."""
    existing: list[str] = []
    created: list[str] = []
    seen_e, seen_c = set(), set()
    lines = (patch_text or "").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old_rel = _patch_header_relpath(ln[4:], "a/")
            new_rel = _patch_header_relpath(lines[i + 1][4:], "b/")
            if old_rel is None and new_rel is None:
                raise PatchPathError("patch cannot use /dev/null for both paths")
            if old_rel is None:
                if new_rel not in seen_c:
                    seen_c.add(new_rel)
                    created.append(new_rel)
            elif old_rel not in seen_e:
                seen_e.add(old_rel)
                existing.append(old_rel)
    return existing, created


def save_clean_test_files(task_dir: Path, grader_dir: Path, test_patch: str) -> list[str]:
    """Snapshot unmodified base_commit copies of files modified by `test_patch` into `grader_dir/clean_tests`."""
    existing, created = extract_patch_touched_files(test_patch)
    patch_ok, patch_err = check_patch_in_dir(task_dir, test_patch)
    if not patch_ok:
        raise ValueError(f"test patch failed preflight: {patch_err}")
    clean_root = _resolved_beneath(grader_dir, "clean_tests")
    task_root = Path(task_dir).resolve()
    for rel in existing:
        src = _resolved_beneath(task_dir, rel)
        if src.is_file() and not (task_root / rel).is_symlink():
            dst = _resolved_beneath(clean_root, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return created


def grade_swe_dir(
    grader_dir: Path,
    work_dir: Path,
    timeout: int = SWE_DEFAULT_WALL_TIMEOUT,
    venv_dir: str | Path | None = None,
    apply_gold: bool = False,
    *,
    cpu_limit: int | None = None,
    model_patch: str | None = None,
    allow_legacy: bool | None = None,
) -> dict:
    """Grade a SWE-bench / SWE-smith workspace against official `test_patch.diff` (or clean tests) + F2P/P2P.

    When `model_patch` is provided (not None), `work_dir` is treated as the clean base tree and only
    `model_patch` is applied before `test_patch.diff`, guaranteeing local grading evaluates the exact
    same patch exported for official SWE-bench Docker verification.
    """
    started = time.monotonic()
    grader_dir, work_dir = Path(grader_dir), Path(work_dir)
    spec_file = grader_dir / "swe_spec.json"
    if not spec_file.is_file():
        return {"status": "test_error", "detail": "missing swe_spec.json", "grade_infra_error": True,
                "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    isolated = grader_dir / ISOLATED_TESTS
    use_isolated = isolated.exists() or isolated.is_symlink() or not legacy_grading_enabled(allow_legacy)
    if use_isolated and (not isolated.is_dir() or isolated.is_symlink()):
        result = grade_isolated_suite(isolated, work_dir, timeout)
        return {**result, "swe_grader_protocol": result["grading_protocol"]}
    if use_isolated and (not work_dir.is_dir() or protected_paths_overlap(work_dir, grader_dir)):
        result = unavailable("Submission directory is missing or contains the protected grader directory")
        return {**result, "swe_grader_protocol": result["grading_protocol"]}
    test_patch_path = grader_dir / "test_patch.diff"
    test_patch = test_patch_path.read_text(encoding="utf-8") if not use_isolated and test_patch_path.is_file() else ""
    gold_patch = (grader_dir / "gold_patch.diff").read_text(encoding="utf-8") if (grader_dir / "gold_patch.diff").is_file() else ""
    f2p = spec.get("fail_to_pass") or []
    p2p = spec.get("pass_to_pass") or []
    runner = spec.get("runner", "pytest")
    use_venv = venv_dir or spec.get("venv_dir") or ""
    reverse_gold = bool(spec.get("reverse_gold_patch", False))
    grader_protocol = ISOLATED_GRADER_PROTOCOL if use_isolated else (
        SWE_GRADER_PROTOCOL_SMITH if reverse_gold else SWE_GRADER_PROTOCOL_VERIFIED
    )
    cpu_s = int(cpu_limit if cpu_limit is not None else timeout)
    try:
        extract_patch_touched_files(test_patch)
    except PatchPathError as exc:
        return {"status": "test_error", "detail": f"unsafe test_patch path: {exc}", "grade_infra_error": True,
                "swe_grader_protocol": grader_protocol,
                "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
    patch_ok, patch_err = check_patch_in_dir(work_dir, test_patch)
    if not patch_ok:
        return {"status": "test_error", "detail": f"test_patch failed: preflight: {patch_err}",
                "grade_infra_error": True, "swe_grader_protocol": grader_protocol,
                "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}

    with tempfile.TemporaryDirectory(prefix="oca-swe-grade-") as tmp:
        tmp_p = Path(tmp)
        _safe_copy_tree(work_dir, tmp_p)
        if model_patch is not None:
            if model_patch.strip():
                ok_m, err_m = apply_patch_in_dir(tmp_p, model_patch)
                if not ok_m:
                    return {"status": "fail", "detail": f"model_patch failed: {err_m}",
                            "swe_grader_protocol": grader_protocol,
                            "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
        # Restore unmodified test files (matching official SWE-bench `git checkout base_commit -- <test_files>`)
        clean_tests = grader_dir / "clean_tests"
        if not use_isolated and clean_tests.is_dir():
            _safe_copy_tree(clean_tests, tmp_p)
        if apply_gold and gold_patch:
            ok_g, err_g = apply_patch_in_dir(tmp_p, gold_patch, reverse=reverse_gold)
            if not ok_g:
                return {"status": "test_error", "detail": f"gold patch failed: {err_g}", "grade_infra_error": True,
                        "swe_grader_protocol": grader_protocol,
                        "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
        if use_isolated:
            result = grade_isolated_suite(isolated, tmp_p, timeout, venv=use_venv, cpu_limit=cpu_s)
            return {**result, "swe_grader_protocol": result["grading_protocol"]}
        if test_patch:
            ok_t, err_t = apply_patch_in_dir(tmp_p, test_patch)
            if not ok_t:
                return {"status": "test_error", "detail": f"test_patch failed: {err_t}", "grade_infra_error": True,
                        "swe_grader_protocol": grader_protocol,
                        "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}

        py_exe = sys.executable
        sandbox_venv = None
        if use_venv:
            cand = Path(use_venv) / "bin/python"
            if cand.is_file():
                py_exe = str(cand)
                sandbox_venv = use_venv

        py_paths = [_SANDBOX_WORK]
        if (tmp_p / "src").is_dir():
            py_paths.insert(0, f"{_SANDBOX_WORK}/src")
        env = {
            "PYTHONPATH": ":".join(py_paths),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not use_venv:
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

        if runner == "django_runtests":
            labels = spec.get("django_labels") or extract_django_test_labels(f2p + p2p, test_patch)
            if not labels:
                return {"status": "test_error", "detail": "no django test labels", "grade_infra_error": True,
                        "swe_grader_protocol": grader_protocol,
                        "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
            cmd = ["-B", "tests/runtests.py", "--verbosity=1", "--parallel=1", *labels]
        else:
            # Preserve historical SWE-smith reward shaping; Verified scoring runs every listed regression.
            regressions = p2p[:25] if spec.get("reverse_gold_patch") else p2p
            targets = list(dict.fromkeys([*f2p, *regressions]))
            if not targets:
                return {"status": "test_error", "detail": "no pytest targets", "grade_infra_error": True,
                        "swe_grader_protocol": grader_protocol,
                        "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
            # Handle bare function names (e.g. sympy/sympy uses `test_issue_11617` without file path)
            has_paths = any((".py" in t or "/" in t or "::" in t) for t in targets)
            if not has_paths:
                test_files = spec.get("test_files") or extract_patch_py_files(test_patch)
                if not test_files:
                    return {"status": "test_error", "detail": "bare test names without test_files", "grade_infra_error": True,
                            "swe_grader_protocol": grader_protocol,
                            "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
                bare_targets = targets[:30] if spec.get("reverse_gold_patch") else targets
                k_expr = " or ".join(dict.fromkeys(t.split("[", 1)[0] for t in bare_targets))
                cmd = ["-B", "-m", "pytest", "-q", "--tb=short",
                       "-o", "cache_dir=/tmp/oca_pytest_cache_unused", "-p", "no:cacheprovider",
                       "-k", k_expr, *test_files]
            else:
                cmd = ["-B", "-m", "pytest", "-q", "--tb=short",
                       "-o", "cache_dir=/tmp/oca_pytest_cache_unused", "-p", "no:cacheprovider", *targets]

        try:
            proc = _run_in_grader_sandbox(
                py_exe, cmd, workspace=tmp_p, env=env, timeout=timeout, cpu_seconds=cpu_s,
                venv_dir=sandbox_venv,
            )
        except subprocess.TimeoutExpired:
            return {"status": "test_timeout", "swe_grader_protocol": grader_protocol,
                    "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
        except _OutputLimitExceeded:
            return {"status": "test_error", "detail": "grader output limit exceeded",
                    "swe_grader_protocol": grader_protocol,
                    "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}
        except GraderSandboxUnavailable as exc:
            return {"status": "test_error", "detail": f"grader sandbox unavailable: {exc}",
                    "grade_infra_error": True, "swe_grader_protocol": grader_protocol,
                    "passed": 0, "total": 0, "wall_seconds": round(time.monotonic() - started, 3)}

    out = proc.stdout.decode(errors="replace")
    err = proc.stderr.decode(errors="replace")
    combined = out + "\n" + err
    if runner == "django_runtests":
        passed, failed, errors = parse_django_runtests_output(combined, proc.returncode)
        total = passed + failed + errors
    else:
        counts = _parse_pytest_counts(combined)
        passed = counts["passed"]
        failed = counts["failed"]
        errors = counts["error"]
        total = passed + failed + errors

    if proc.returncode == 0 and total > 0 and passed == total:
        status = "pass"
    elif total == 0 or (errors > 0 and passed == 0 and failed == 0):
        status = "test_error"
    else:
        status = "fail"
    return {
        "status": status,
        "swe_grader_protocol": grader_protocol,
        "wall_seconds": round(time.monotonic() - started, 3),
        "passed": passed,
        "total": total,
        "failed": failed,
        "errors": errors,
        "stdout_tail": out[-1500:],
        "stderr": err[-2000:],
    }


def grade_swe_workspace(task, work_dir: Path, timeout: int = SWE_DEFAULT_WALL_TIMEOUT, *,
                        cpu_limit: int | None = None, model_patch: str | None = None,
                        allow_legacy: bool | None = None) -> dict:
    return grade_swe_dir(
        task.grader_dir, work_dir, timeout=timeout, venv_dir=getattr(task, "venv_dir", ""),
        cpu_limit=cpu_limit, model_patch=model_patch, allow_legacy=allow_legacy,
    )


def format_swe_task_md(repo: str, instance_id: str, problem_statement: str, runner: str) -> str:
    hint = (
        "Run `python tests/runtests.py <app_label>` to verify your fix."
        if runner == "django_runtests"
        else "Run `pytest <test_path>` to verify your fix."
    )
    return (
        f"# Issue: `{instance_id}` (`{repo}`)\n\n"
        f"## Problem Statement\n\n"
        f"{problem_statement.strip()}\n\n"
        f"## Verification Hint\n"
        f"Locate the root cause in the repository source files, apply a minimal clean fix, and avoid regressions. "
        f"{hint}\n"
    )


def _validate_swe_instance_id(instance_id: object) -> str:
    """Return a short, portable basename suitable for one SWE task directory."""
    if not isinstance(instance_id, str) or not instance_id or len(instance_id) > 128:
        raise ValueError(f"unsafe SWE instance_id: {instance_id!r}")
    windows_path = PureWindowsPath(instance_id)
    if (
        instance_id in {".", ".."}
        or "/" in instance_id
        or "\\" in instance_id
        or windows_path.drive
        or windows_path.root
        or instance_id.endswith(".")
        or any(unicodedata.category(char) == "Cc" for char in instance_id)
        or _SWE_INSTANCE_ID_RE.fullmatch(instance_id) is None
    ):
        raise ValueError(f"unsafe SWE instance_id: {instance_id!r}")
    return instance_id


def _load_swe_build_protocol(protocol_file: Path | None) -> tuple[set[str], str]:
    """Load safe task IDs and an immutable dataset revision from a frozen protocol."""
    if protocol_file is None:
        raise ValueError("SWE-Verified builds require a frozen protocol file")
    ids, pdoc = frozen_task_ids(Path(protocol_file), "instance_ids")
    revision = pdoc.get("dataset_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError(f"{protocol_file} must pin dataset_revision to a 40-character commit SHA")
    return {_validate_swe_instance_id(instance_id) for instance_id in ids}, revision


def _safe_swe_instance_dir(root: Path, instance_id: object) -> Path:
    """Resolve one validated instance directory and require it to be an exact child of root."""
    safe_id = _validate_swe_instance_id(instance_id)
    resolved_root = Path(root).resolve()
    destination = (resolved_root / safe_id).resolve()
    try:
        destination.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"SWE instance path escapes {resolved_root}: {instance_id!r}") from exc
    if destination.parent != resolved_root or destination.name != safe_id:
        raise ValueError(f"SWE instance path is not a direct child of {resolved_root}: {instance_id!r}")
    return destination


def validate_frozen_subset(tasks) -> None:
    ids, _ = frozen_task_ids(SWE_VERIFIED_FROZEN_PROTOCOL, "instance_ids")
    actual = {t.id for t in tasks if t.task_dir.is_dir() and t.grader_dir.is_dir()}
    if actual != set(ids) or len(tasks) != len(ids):
        raise ValueError(f"Frozen SWE-Verified subset mismatch, missing={sorted(set(ids) - actual)}, "
                         f"unexpected={sorted(actual - set(ids))}")


def build_swe_verified_subset(
    out_dir: Path,
    venv_root: Path,
    clone_root: Path,
    max_total: int = 60,
    freeze_protocol: Path | None = None,
    protocol_file: Path | None = SWE_VERIFIED_FROZEN_PROTOCOL,
) -> dict:
    from datasets import load_dataset

    allowed_ids, revision = _load_swe_build_protocol(protocol_file)
    max_total = len(allowed_ids)

    ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test", revision=revision)
    by_repo: dict[str, list[dict]] = {r: [] for r in PURE_PYTHON_SPECS}
    for row in ds:
        r = row["repo"]
        iid = _validate_swe_instance_id(row["instance_id"])
        if r in by_repo and iid in allowed_ids:
            candidate = dict(row)
            candidate["instance_id"] = iid
            by_repo[r].append(candidate)

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_out = out_dir.resolve()
    tasks_root = resolved_out / "tasks"
    grader_root = resolved_out / "grader"
    for output_root in (tasks_root, grader_root):
        if output_root.resolve() != output_root:
            raise ValueError(f"SWE output root must not be a symlink: {output_root}")
    accepted: list[dict] = []

    for repo, spec in PURE_PYTHON_SPECS.items():
        if len(accepted) >= max_total:
            break
        want = len(by_repo[repo])
        # Prefer newer issues first (best Python 3.11 compatibility & modern APIs)
        candidates = sorted(by_repo[repo], key=lambda x: x["instance_id"], reverse=True)
        if not candidates:
            continue
        print(f"[swe_verified] setting up {repo} (want {want} from {len(candidates)} candidates)...", flush=True)
        vdir = ensure_repo_venv(venv_root, spec["slug"], spec["deps"])
        mirror = ensure_git_mirror(clone_root, repo)

        got = 0
        for row in candidates:
            if got >= want:
                break
            iid = row["instance_id"]
            tdir = _safe_swe_instance_dir(tasks_root, iid)
            gdir = _safe_swe_instance_dir(grader_root, iid)
            f2p = parse_swe_test_list(row.get("FAIL_TO_PASS"))
            p2p = parse_swe_test_list(row.get("PASS_TO_PASS"))
            if not f2p:
                continue

            if not (tdir / "TASK.md").is_file() or not (gdir / "swe_spec.json").is_file():
                shutil.rmtree(tdir, ignore_errors=True)
                shutil.rmtree(gdir, ignore_errors=True)
                try:
                    export_commit(mirror, row["base_commit"], tdir)
                except Exception as e:
                    print(f"  [skip {iid}] archive err: {e}", flush=True)
                    continue
                (tdir / "TASK.md").write_text(
                    format_swe_task_md(repo, iid, row["problem_statement"], spec["runner"]), encoding="utf-8"
                )
                gdir.mkdir(parents=True, exist_ok=True)
                tpatch = row.get("test_patch") or ""
                (gdir / "test_patch.diff").write_text(tpatch, encoding="utf-8")
                (gdir / "gold_patch.diff").write_text(row.get("patch") or "", encoding="utf-8")
                save_clean_test_files(tdir, gdir, tpatch)
                swe_spec = {
                    "instance_id": iid,
                    "repo": repo,
                    "base_commit": row["base_commit"],
                    "runner": spec["runner"],
                    "venv_dir": str(vdir),
                    "fail_to_pass": f2p,
                    "pass_to_pass": p2p,
                    "django_labels": extract_django_test_labels(f2p + p2p, tpatch)
                    if spec["runner"] == "django_runtests" else [],
                }
                (gdir / "swe_spec.json").write_text(json.dumps(swe_spec, indent=2) + "\n", encoding="utf-8")
            elif not (gdir / "clean_tests").is_dir() and (gdir / "test_patch.diff").is_file():
                save_clean_test_files(tdir, gdir, (gdir / "test_patch.diff").read_text(encoding="utf-8"))

            # Refresh venv_dir in swe_spec.json when upgrading Python version on cached dirs
            spec_p = gdir / "swe_spec.json"
            if spec_p.is_file():
                sdoc = json.loads(spec_p.read_text(encoding="utf-8"))
                if sdoc.get("venv_dir") != str(vdir):
                    sdoc["venv_dir"] = str(vdir)
                    spec_p.write_text(json.dumps(sdoc, indent=2) + "\n", encoding="utf-8")

            # Hard verification gate: base MUST fail, gold MUST pass 100% under the same runtime budgets
            # AND gold patch must pass the protected-test-asset audit + clean-base patch replay.
            wall_t, cpu_t = resolve_swe_grade_budgets()
            gold_overlaps = audit_gold_patch_protected_overlap(gdir)
            if gold_overlaps:
                print(f"  [skip {iid}] gold patch touches protected test assets: {gold_overlaps}", flush=True)
                shutil.rmtree(tdir, ignore_errors=True)
                shutil.rmtree(gdir, ignore_errors=True)
                continue
            res_base = grade_swe_dir(gdir, tdir, timeout=wall_t, cpu_limit=cpu_t, venv_dir=vdir, allow_legacy=True)
            if res_base["status"] != "fail":
                shutil.rmtree(tdir, ignore_errors=True)
                shutil.rmtree(gdir, ignore_errors=True)
                continue
            gold_text = (gdir / "gold_patch.diff").read_text(encoding="utf-8") if (gdir / "gold_patch.diff").is_file() else ""
            res_gold = grade_swe_dir(gdir, tdir, timeout=wall_t, cpu_limit=cpu_t, venv_dir=vdir,
                                     model_patch=gold_text, allow_legacy=True)
            if res_gold["status"] != "pass":
                shutil.rmtree(tdir, ignore_errors=True)
                shutil.rmtree(gdir, ignore_errors=True)
                continue

            got += 1
            accepted.append({
                "id": iid,
                "split": "swe_verified",
                "kind": "swe_verified",
                "domain": f"swe_{spec['slug']}",
                "repo": repo,
                "base_commit": row["base_commit"],
                "venv_dir": str(vdir),
                "passed": {
                    "base": f"{res_base['passed']}/{res_base['total']}",
                    "gold": f"{res_gold['passed']}/{res_gold['total']}",
                },
            })
            print(f"  [OK {got}/{want}] {iid}: base={res_base['passed']}/{res_base['total']} -> gold={res_gold['passed']}/{res_gold['total']}", flush=True)

    accepted.sort(key=lambda r: r["id"])
    missing = allowed_ids - {row["id"] for row in accepted}
    if missing:
        raise RuntimeError(f"Frozen SWE-Verified tasks failed build or grading: {sorted(missing)}")
    atomic_json(out_dir / "manifest.json", {"tasks": accepted, "dataset_revision": revision})
    summary = {
        "benchmark": "SWE-bench/SWE-bench_Verified (Pure-Python Zero-Docker Verified Subset)",
        "n_verified": len(accepted),
        "dataset_revision": revision,
        "by_repo": {r: sum(1 for a in accepted if a["repo"] == r) for r in PURE_PYTHON_SPECS},
        "instance_ids": [a["id"] for a in accepted],
    }
    if freeze_protocol:
        freeze_protocol.parent.mkdir(parents=True, exist_ok=True)
        freeze_protocol.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SWE-BENCH VERIFIED PURE-PYTHON SUBSET READY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "instance_ids"}, indent=2), flush=True)
    return summary


def main():
    from oca.paths import default_swe_mirrors_dir, default_swe_venvs_dir
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "swe_verified_v1")
    ap.add_argument("--venv-root", type=Path, default=default_swe_venvs_dir())
    ap.add_argument("--clone-root", type=Path, default=default_swe_mirrors_dir())
    ap.add_argument("--max-total", type=int, default=60)
    ap.add_argument("--freeze-protocol", type=Path, default=None)
    ap.add_argument("--protocol", type=Path, default=SWE_VERIFIED_FROZEN_PROTOCOL,
                    help="Rebuild exact frozen instance_ids and dataset revision from protocol JSON")
    ap.add_argument("--check", action="store_true", help="Check that the full frozen subset is present and exit")
    args = ap.parse_args()
    if args.check:
        try:
            validate_frozen_subset(load(split="swe_verified"))
        except ValueError as exc:
            ap.error(str(exc))
        return
    build_swe_verified_subset(
        args.out_dir, args.venv_root, args.clone_root, args.max_total,
        freeze_protocol=args.freeze_protocol, protocol_file=args.protocol,
    )


if __name__ == "__main__":
    main()
