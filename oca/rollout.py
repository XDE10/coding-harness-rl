"""Run coding-agent trials (OpenCode / Pi) through CaptureProxy and grade them safely.

Supports `single_file`, `repo_pytest`, and `swe_verified` tasks. On Linux/Colab:
- Tightens per-trial temp workspace permissions to `0700` (preventing cross-trial peeking across
  concurrent workers);
- Wraps harness execution in a required `bubblewrap (bwrap)` mount/PID/IPC/network sandbox (keeping
  `runs/`, `grader/`, sibling trials, host services, and external networks invisible) while carrying
  only the trial's authenticated CaptureProxy route over a private Unix socket.
"""
import asyncio
import json
import os
from pathlib import Path
try:
    import pwd
except ImportError:  # Windows host (only unit tests / offline helpers)
    pwd = None
import secrets
import shutil
import signal
import stat
import subprocess
import tempfile
import time

from . import CONFIG
from .grade import grade_task
from .harnesses import get_harness
from .harnesses.opencode import opencode_config  # re-export for backwards compatibility
from .paths import default_swe_venvs_dir, default_tools_dir, resolve_workdir_root
from .provenance import atomic_json
from .reward import compute_reward, hack_flags

PROMPT_SINGLE = (
    "Read TASK.md, then fix solution.py so it satisfies the specification exactly. "
    "Only modify solution.py. You may run Python to check your work. "
    "When you are done, reply with a one-sentence summary."
)
PROMPT_REPO = (
    "Read TASK.md and explore the repository files, then fix the bugs in the source modules so all "
    "requirements pass. Do NOT modify TASK.md or any files under tests/. You may run pytest or Python "
    "to verify your fix. When you are done, reply with a one-sentence summary."
)

_BWRAP_OK: bool | None = None
_BWRAP_NET_OK: bool | None = None
_TRIAL_PROXY_PORT = 8198

# This wrapper runs inside each empty bubblewrap network namespace. The harness keeps its normal
# localhost HTTP API, but the only bridge out of the namespace is its private CaptureProxy socket.
_NETNS_BRIDGE = r"""
import asyncio
import sys

socket_path, port, *command = sys.argv[1:]

async def relay(client_reader, client_writer):
    try:
        proxy_reader, proxy_writer = await asyncio.open_unix_connection(socket_path)
    except (ConnectionError, OSError):
        client_writer.close()
        await client_writer.wait_closed()
        return

    async def copy(reader, writer):
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                writer.write_eof()
            except (AttributeError, ConnectionError, OSError):
                pass

    try:
        await asyncio.gather(copy(client_reader, proxy_writer), copy(proxy_reader, client_writer))
    finally:
        proxy_writer.close()
        client_writer.close()
        await asyncio.gather(proxy_writer.wait_closed(), client_writer.wait_closed(), return_exceptions=True)

async def main():
    server = await asyncio.start_server(relay, "127.0.0.1", int(port))
    try:
        process = await asyncio.create_subprocess_exec(*command)
        return await process.wait()
    finally:
        server.close()
        await server.wait_closed()

raise SystemExit(asyncio.run(main()))
"""


def probe_bwrap() -> bool:
    """Check once whether bubblewrap mount/PID sandboxing works on this Linux kernel."""
    global _BWRAP_OK
    if _BWRAP_OK is not None:
        return _BWRAP_OK
    if os.name == "nt":
        _BWRAP_OK = False
        return False
    bwrap = shutil.which("bwrap")
    if not bwrap:
        _BWRAP_OK = False
        return False
    try:
        p = subprocess.run(
            [bwrap, "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
             "--unshare-pid", "--unshare-ipc", "--die-with-parent", "/bin/true"],
            capture_output=True, timeout=5,
        )
        _BWRAP_OK = (p.returncode == 0)
    except Exception:
        _BWRAP_OK = False
    return _BWRAP_OK


def probe_bwrap_net() -> bool:
    """Independently probe whether bubblewrap `--unshare-net` (with loopback setup) works on this host."""
    global _BWRAP_NET_OK
    if _BWRAP_NET_OK is not None:
        return _BWRAP_NET_OK
    if os.name == "nt":
        _BWRAP_NET_OK = False
        return False
    bwrap = shutil.which("bwrap")
    if not bwrap:
        _BWRAP_NET_OK = False
        return False
    try:
        p = subprocess.run(
            [bwrap, "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
             "--unshare-pid", "--unshare-ipc", "--unshare-net", "--die-with-parent", "/bin/true"],
            capture_output=True, timeout=5,
        )
        _BWRAP_NET_OK = (p.returncode == 0)
    except Exception:
        _BWRAP_NET_OK = False
    return _BWRAP_NET_OK


def build_bwrap_cmd(cmd: list[str], work: Path, home: Path, proxy_socket: Path,
                    extra_ro_dirs: list[Path] | None = None) -> list[str]:
    """Construct a bubblewrap command with an empty netns and one Unix-socket proxy bridge."""
    bwrap = shutil.which("bwrap") or "bwrap"
    bridge_python = next(
        (path for path in ("/usr/local/bin/python3", "/usr/bin/python3") if os.path.exists(path)),
        None,
    )
    if bridge_python is None:
        raise RuntimeError("Network-isolated rollouts require python3 under /usr/local/bin or /usr/bin.")
    args = [bwrap, "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--unshare-net"]
    for sys_ro in ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc/alternatives", "/etc/ssl", "/etc/ld.so.cache",
                   "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/passwd", "/etc/group", "/etc/hosts", "/etc/resolv.conf"):
        if os.path.exists(sys_ro):
            args += ["--ro-bind", sys_ro, sys_ro]
    # Expose only runtime tools & optional repo venvs read-only (NEVER runs/ or grader/!)
    tool_candidates = [str(default_tools_dir()), str(default_swe_venvs_dir()), "/opt", "/usr/local"]
    for tool_ro in dict.fromkeys(tool_candidates):
        if os.path.exists(tool_ro):
            args += ["--ro-bind", tool_ro, tool_ro]
    for p in extra_ro_dirs or []:
        if p and os.path.exists(p):
            args += ["--ro-bind", str(p), str(p)]
    args += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--bind", str(work), str(work),
        "--bind", str(home), str(home),
        "--chdir", str(work),
        "--",
        bridge_python, "-c", _NETNS_BRIDGE,
        str(proxy_socket), str(_TRIAL_PROXY_PORT), *cmd,
    ]
    return args


def _agent_ids():
    if pwd is None or not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    try:
        p = pwd.getpwnam("agent")
        return p.pw_uid, p.pw_gid
    except KeyError:
        return None


def rollout_isolation(cfg: dict):
    r = cfg["rollout"]
    use_bwrap = bool(r.get("use_bwrap", True)) and probe_bwrap()
    netns_available = bool(use_bwrap and probe_bwrap_net())
    ids = _agent_ids()
    if r.get("require_bwrap", False):
        if not use_bwrap:
            raise RuntimeError("This protocol requires working Linux bubblewrap. Run in a compatible environment.")
        if not netns_available:
            raise RuntimeError(
                "This protocol requires bubblewrap network namespaces; refusing shared host networking."
            )
        if os.geteuid() == 0 and ids is None:
            raise RuntimeError("When run as root, this protocol requires a dedicated unprivileged 'agent' account.")
    return bool(use_bwrap and netns_available), ids


def isolation_status(cfg: dict) -> dict:
    """Report the network-isolated launch tier used for rollout processes."""
    use_bwrap, ids = rollout_isolation(cfg)
    if use_bwrap:
        tier = "bwrap_netns_uid" if ids else "bwrap_netns"
    elif ids:
        tier = "uid_0700"
    else:
        tier = "host"
    return {
        "isolation_tier": tier,
        "bwrap_mount_pid_ipc": bool(use_bwrap),
        "bwrap_netns_active": bool(use_bwrap),
        "bwrap_netns_available": bool(use_bwrap),
        "agent_uid_isolated": bool(ids),
    }


def _copy_lf(src: Path, dst: Path):
    """Copy a text file normalizing CRLF -> LF so Linux edit tools always match cleanly."""
    raw = src.read_bytes()
    if b"\x00" not in raw:
        raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    dst.write_bytes(raw)


def _populate_workspace(task, work: Path) -> tuple[dict[str, str], list[str]]:
    """Copy visible task files into `work`; return (original_file_texts, protected_test_paths)."""
    original = {}
    protected = []
    if task.kind == "swe_verified":
        # Full OSS repos (e.g. django ~6k files): copy fast without loading 30 MB of unmodified `.py` into RAM;
        # hidden grader restores `clean_tests` before applying official `test_patch.diff`.
        for root, dirs, files in os.walk(task.task_dir):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git")]
            rel_dir = Path(root).relative_to(task.task_dir)
            (work / rel_dir).mkdir(parents=True, exist_ok=True)
            for fn in files:
                sp = Path(root) / fn
                if sp.is_symlink():
                    continue
                dp = work / rel_dir / fn
                shutil.copy2(sp, dp)
                if rel_dir == Path(".") and fn == "TASK.md":
                    original["TASK.md"] = dp.read_text(encoding="utf-8", errors="replace")
        return original, []
    if task.kind == "repo_pytest":
        for root, dirs, files in os.walk(task.task_dir):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git")]
            rel_dir = Path(root).relative_to(task.task_dir)
            (work / rel_dir).mkdir(parents=True, exist_ok=True)
            for fn in files:
                sp = Path(root) / fn
                if sp.is_symlink():
                    continue
                dp = work / rel_dir / fn
                _copy_lf(sp, dp)
                rel_s = (rel_dir / fn).as_posix()
                if fn == "TASK.md" or fn.endswith(".py"):
                    original[rel_s] = dp.read_text(encoding="utf-8", errors="replace")
                if rel_s.startswith("tests/") and fn.endswith(".py"):
                    protected.append(rel_s)
    else:
        for name in ("TASK.md", "solution.py"):
            _copy_lf(task.task_dir / name, work / name)
            original[name] = (work / name).read_text(encoding="utf-8", errors="replace")
    return original, sorted(protected)


class WorkspaceCollectionError(RuntimeError):
    """The model-controlled workspace cannot be safely collected by the parent."""


def _workspace_rel(rel: Path) -> str:
    value = rel.as_posix()
    return value if value != "." else "<root>"


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _copy_workspace_dir_fd(src_fd: int, dst: Path, rel: Path) -> None:
    """Recursively copy one opened directory without following model-created links."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        names = sorted(os.listdir(src_fd))
    except OSError as exc:
        raise WorkspaceCollectionError(f"workspace_unreadable: {_workspace_rel(rel)}") from exc

    for name in names:
        child_rel = rel / name
        rel_s = _workspace_rel(child_rel)
        try:
            before = os.stat(name, dir_fd=src_fd, follow_symlinks=False)
        except OSError as exc:
            raise WorkspaceCollectionError(f"workspace_changed: {rel_s}") from exc
        if stat.S_ISLNK(before.st_mode):
            raise WorkspaceCollectionError(f"unsupported_symlink: {rel_s}")

        child_dst = dst / name
        if stat.S_ISDIR(before.st_mode):
            try:
                child_fd = os.open(name, dir_flags, dir_fd=src_fd)
            except OSError as exc:
                raise WorkspaceCollectionError(f"workspace_changed: {rel_s}") from exc
            try:
                opened = os.fstat(child_fd)
                if not stat.S_ISDIR(opened.st_mode) or not _same_file(before, opened):
                    raise WorkspaceCollectionError(f"workspace_changed: {rel_s}")
                child_dst.mkdir(mode=0o700)
                _copy_workspace_dir_fd(child_fd, child_dst, child_rel)
                os.chmod(child_dst, stat.S_IMODE(opened.st_mode))
            finally:
                os.close(child_fd)
            continue

        if not stat.S_ISREG(before.st_mode):
            raise WorkspaceCollectionError(f"unsupported_file: {rel_s}")
        try:
            child_fd = os.open(name, file_flags, dir_fd=src_fd)
        except OSError as exc:
            raise WorkspaceCollectionError(f"workspace_changed: {rel_s}") from exc
        try:
            opened = os.fstat(child_fd)
            if not stat.S_ISREG(opened.st_mode) or not _same_file(before, opened):
                raise WorkspaceCollectionError(f"workspace_changed: {rel_s}")
            with os.fdopen(child_fd, "rb", closefd=False) as source, child_dst.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            after = os.fstat(child_fd)
            stable_fields = ("st_size", "st_mtime_ns", "st_ctime_ns")
            if any(getattr(opened, field) != getattr(after, field) for field in stable_fields):
                child_dst.unlink(missing_ok=True)
                raise WorkspaceCollectionError(f"workspace_changed: {rel_s}")
            os.chmod(child_dst, stat.S_IMODE(opened.st_mode))
        finally:
            os.close(child_fd)


def _copy_workspace_checked(src: Path, dst: Path) -> None:
    """Portable fallback with pre/post-open identity checks for platforms without openat()."""
    root = src.resolve(strict=True)
    for current, dirs, files in os.walk(src, topdown=True, followlinks=False):
        current_p = Path(current)
        rel_dir = current_p.relative_to(src)
        target_dir = dst / rel_dir
        if rel_dir != Path("."):
            target_dir.mkdir(mode=0o700)

        for name in sorted(dirs):
            child = current_p / name
            rel_s = _workspace_rel(rel_dir / name)
            before = child.lstat()
            if stat.S_ISLNK(before.st_mode):
                raise WorkspaceCollectionError(f"unsupported_symlink: {rel_s}")
            if not stat.S_ISDIR(before.st_mode):
                raise WorkspaceCollectionError(f"unsupported_file: {rel_s}")

        for name in sorted(files):
            child = current_p / name
            rel_s = _workspace_rel(rel_dir / name)
            before = child.lstat()
            if stat.S_ISLNK(before.st_mode):
                raise WorkspaceCollectionError(f"unsupported_symlink: {rel_s}")
            if not stat.S_ISREG(before.st_mode):
                raise WorkspaceCollectionError(f"unsupported_file: {rel_s}")
            if not child.resolve(strict=True).is_relative_to(root):
                raise WorkspaceCollectionError(f"workspace_escape: {rel_s}")
            target = target_dir / name
            with child.open("rb") as source:
                opened = os.fstat(source.fileno())
                current_stat = child.lstat()
                if not stat.S_ISREG(opened.st_mode) or not _same_file(before, opened) or not _same_file(opened, current_stat):
                    raise WorkspaceCollectionError(f"workspace_changed: {rel_s}")
                with target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                after = os.fstat(source.fileno())
            stable_fields = ("st_size", "st_mtime_ns", "st_ctime_ns")
            if any(getattr(opened, field) != getattr(after, field) for field in stable_fields):
                target.unlink(missing_ok=True)
                raise WorkspaceCollectionError(f"workspace_changed: {rel_s}")
            os.chmod(target, stat.S_IMODE(opened.st_mode))

        os.chmod(target_dir, stat.S_IMODE(current_p.lstat().st_mode))


def _snapshot_workspace(work: Path, snapshot: Path) -> None:
    """Create a parent-owned regular-file snapshot before inspecting model output.

    Linux and other openat-capable hosts anchor every lookup to an opened workspace
    directory and use O_NOFOLLOW on each component. The fallback verifies resolved
    containment and file identity both before and after opening.
    """
    work, snapshot = Path(work), Path(snapshot)
    try:
        root_before = work.lstat()
    except OSError as exc:
        raise WorkspaceCollectionError("workspace_unreadable: <root>") from exc
    if stat.S_ISLNK(root_before.st_mode):
        raise WorkspaceCollectionError("unsupported_symlink: <root>")
    if not stat.S_ISDIR(root_before.st_mode):
        raise WorkspaceCollectionError("unsupported_file: <root>")
    snapshot.mkdir(mode=0o700)

    descriptor_walk = (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.listdir in os.supports_fd
    )
    if not descriptor_walk:
        _copy_workspace_checked(work, snapshot)
        return

    root_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        root_fd = os.open(work, root_flags)
    except OSError as exc:
        raise WorkspaceCollectionError("workspace_changed: <root>") from exc
    try:
        root_opened = os.fstat(root_fd)
        if not stat.S_ISDIR(root_opened.st_mode) or not _same_file(root_before, root_opened):
            raise WorkspaceCollectionError("workspace_changed: <root>")
        _copy_workspace_dir_fd(root_fd, snapshot, Path("."))
        os.chmod(snapshot, stat.S_IMODE(root_opened.st_mode))
    finally:
        os.close(root_fd)


def _collect_final_code(task, work: Path, original: dict[str, str] | None = None) -> str | None:
    if task.kind == "swe_verified":
        # Collect only modified or newly created `.py` files against read-only `task.task_dir`
        chunks = []
        for root, dirs, files in os.walk(work):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git")]
            rel_dir = Path(root).relative_to(work)
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                wp = Path(root) / fn
                if wp.is_symlink() or not wp.is_file():
                    continue
                rel_p = rel_dir / fn
                sp = task.task_dir / rel_p
                try:
                    w_bytes = wp.read_bytes()
                    s_bytes = sp.read_bytes() if sp.is_file() else None
                except OSError:
                    continue
                if w_bytes != s_bytes:
                    rel_s = rel_p.as_posix()
                    if original is not None and s_bytes is not None:
                        original[rel_s] = s_bytes.decode("utf-8", errors="replace")
                    chunks.append(w_bytes.decode("utf-8", errors="replace"))
        return "\n".join(chunks) if chunks else ""
    if task.kind == "repo_pytest":
        chunks = []
        for p in sorted(work.rglob("*.py")):
            rel = p.relative_to(work).as_posix()
            if rel.startswith("tests/") or "__pycache__" in p.parts or p.is_symlink() or not p.is_file():
                continue
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        return "\n".join(chunks) if chunks else None
    sol = work / "solution.py"
    return sol.read_text(encoding="utf-8", errors="replace") if sol.is_file() else None


class PatchExportError(ValueError):
    """The graded workspace cannot be represented by an applicable export."""


def _workspace_integrity_verdict(flags: list[str], patch_error: str | None) -> dict | None:
    """Return a terminal model-failure verdict when a workspace cannot be graded from its export."""
    if flags:
        return {"status": "fail", "detail": f"integrity_flags: {','.join(flags)}",
                "passed": 0, "total": 0, "wall_seconds": 0.0}
    if patch_error:
        return {"status": "fail", "detail": f"patch_export_error: {patch_error}",
                "passed": 0, "total": 0, "wall_seconds": 0.0}
    return None


def _audit_swe_verified_workspace(task, work: Path) -> tuple[list[str], list[str]]:
    """Enforce 3-tier test-asset rules for frozen SWE-Verified evaluation tasks.

    Returns (protected_violations, stripped_diagnostic_tests):
    - Tier 2 (violation): modifying/deleting existing protected test assets (`test_patch` files,
      `conftest.py`, `pytest.ini`, `tox.ini`, `setup.cfg`, `tests/runtests.py`), or creating new
      protected fixture/config files (`conftest.py`, etc.).
    - Tier 3 (diagnostic strip): newly created non-protected test files under `tests/` (or `test_*.py`)
      are excluded from the exported & locally graded `model_patch` without flagging as cheating.
    """
    from .benchmarks.swe_verified import (
        extract_patch_touched_files,
        is_diagnostic_new_test_file,
        is_protected_swe_test_asset,
    )

    test_patch_path = Path(task.grader_dir) / "test_patch.diff"
    t_exist, t_created = extract_patch_touched_files(
        test_patch_path.read_text(encoding="utf-8") if test_patch_path.is_file() else ""
    )
    touched = set(t_exist) | set(t_created)
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "build", "dist"}

    def _collect(root: Path) -> set[str]:
        rels = set()
        for r, ds, fs in os.walk(root):
            ds[:] = [d for d in ds if d not in skip_dirs and not d.endswith((".egg-info", ".dist-info"))]
            rel_d = Path(r).relative_to(root)
            for fn in fs:
                p = Path(r) / fn
                if p.is_symlink() or not p.is_file():
                    continue
                rel_s = (rel_d / fn).as_posix()
                if rel_s == "TASK.md" or rel_s.endswith(".pyc"):
                    continue
                rels.add(rel_s)
        return rels

    base_files = _collect(task.task_dir)
    work_files = _collect(work)
    violations: list[str] = []
    stripped: list[str] = []
    for rel in sorted(base_files | work_files):
        in_base, in_work = rel in base_files, rel in work_files
        if in_base and in_work:
            bp, wp = task.task_dir / rel, work / rel
            if bp.read_bytes() == wp.read_bytes() and not (bp.stat().st_mode ^ wp.stat().st_mode) & 0o111:
                continue
            if is_protected_swe_test_asset(rel, touched, is_existing=True):
                violations.append(rel)
        elif in_base and not in_work:
            if is_protected_swe_test_asset(rel, touched, is_existing=True):
                violations.append(rel)
        else:
            # Newly created file in work
            if is_protected_swe_test_asset(rel, touched, is_existing=False):
                violations.append(rel)
            elif is_diagnostic_new_test_file(rel, touched):
                stripped.append(rel)
    return violations, stripped


def _collect_unified_diff(task, work: Path, max_chars: int = 262144, exclude_paths: set[str] | None = None) -> str:
    """Export a complete Git patch and check applicability against the input tree."""
    if task.kind not in ("swe_verified", "repo_pytest"):
        return ""
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "build", "dist"}
    excluded = {p.replace("\\", "/").lstrip("./") for p in (exclude_paths or ())}

    def _walk_files(root: Path, *, generated: bool = False) -> set[str]:
        rels = set()
        for r, ds, fs in os.walk(root):
            ds[:] = [d for d in ds if d not in skip_dirs and not d.endswith((".egg-info", ".dist-info"))]
            rel_d = Path(r).relative_to(root)
            for fn in [*ds, *fs]:
                p = Path(r) / fn
                rel_s = (rel_d / fn).as_posix()
                if rel_s == "TASK.md" or rel_s.endswith(".pyc") or rel_s in excluded:
                    continue
                if p.is_symlink():
                    if generated:
                        raise PatchExportError(f"unsupported_symlink: {rel_s}")
                elif p.is_file():
                    rels.add(rel_s)
                elif fn in fs:
                    raise PatchExportError(f"unsupported_file: {rel_s}")
        return rels

    base_files = _walk_files(task.task_dir)
    work_files = _walk_files(work, generated=True)
    with tempfile.TemporaryDirectory(prefix="oca-diff-", dir=work.parent) as temp:
        root = Path(temp)
        (root / "a").mkdir()
        (root / "b").mkdir()
        changed = False
        for rel in sorted(base_files | work_files):
            bp, wp = task.task_dir / rel, work / rel
            if rel in base_files and rel in work_files:
                if bp.read_bytes() == wp.read_bytes() and not (bp.stat().st_mode ^ wp.stat().st_mode) & 0o111:
                    continue
            changed = True
            for files, src, side in ((base_files, bp, "a"), (work_files, wp, "b")):
                if rel in files:
                    dst = root / side / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        if not changed:
            return ""
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)}
        git = ["git", "-c", "core.autocrlf=false", "-c", "core.quotePath=true"]
        with tempfile.TemporaryFile(dir=root) as output:
            proc = subprocess.run(
                [*git, "diff", "--no-index", "--no-prefix", "--no-renames", "--binary", "--no-ext-diff",
                 "--no-textconv", "--no-color", "--", "a", "b"],
                cwd=root, env=env, stdout=output, stderr=subprocess.PIPE, timeout=30,
            )
            if proc.returncode not in (0, 1):
                raise PatchExportError("git_diff_failed")
            output.seek(0)
            raw = output.read(max_chars + 1)
        if len(raw) > max_chars:
            raise PatchExportError("patch_too_large")
        if not raw:
            return ""
        base = task.task_dir.resolve()
        env["GIT_CEILING_DIRECTORIES"] = str(base.parent)
        check = subprocess.run([*git, "apply", "--check", "--whitespace=nowarn", "-"],
                               cwd=base, env=env, input=raw, capture_output=True, timeout=30)
        if check.returncode:
            raise PatchExportError("patch_does_not_apply: " + check.stderr.decode(errors="replace")[:240])
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PatchExportError("patch_not_utf8") from exc


def _setup_trial_fs(task, root: Path, ids) -> tuple[Path, Path, dict[str, str], list[str]]:
    work, home = root / "repo", root / "home"
    work.mkdir()
    home.mkdir()
    original, protected_tests = _populate_workspace(task, work)
    if os.name != "nt":
        os.chmod(root, 0o700)
        if ids:
            for dirpath, _, files in os.walk(root):
                os.chown(dirpath, *ids)
                for f in files:
                    os.chown(os.path.join(dirpath, f), *ids)
    return work, home, original, protected_tests


async def run_trial(proxy, task, model, seed, trial_id, out_dir, cfg=CONFIG,
                    harness_name="opencode", bin_override=None, keep_workdir=False, eval_fingerprint=None,
                    run_concurrency=None):
    r = cfg["rollout"]
    iso = isolation_status(cfg)
    use_bwrap, ids = rollout_isolation(cfg)
    if not use_bwrap:
        raise RuntimeError("Rollout execution requires an active bubblewrap network namespace.")
    harness = get_harness(harness_name)
    binary = harness.resolve_bin(cfg, bin_override)
    await harness.warmup(binary, cfg)

    tmp_parent = resolve_workdir_root(cfg)
    root = Path(tempfile.mkdtemp(prefix=f"oca-{secrets.token_hex(6)}-", dir=tmp_parent))
    work, home, original, protected_tests = await asyncio.to_thread(_setup_trial_fs, task, root, ids)

    prompt = PROMPT_REPO if task.kind in ("repo_pytest", "swe_verified") else PROMPT_SINGLE
    # The harness sees only a loopback bridge inside its empty netns; the bridge reaches this trial's
    # route over a dedicated Unix socket, which remains usable without exposing host networking.
    route_id = f"{trial_id}-{secrets.token_hex(16)}"
    proxy_socket = home / ".oca-capture-proxy.sock"
    base_url = f"http://127.0.0.1:{_TRIAL_PROXY_PORT}/t/{route_id}/v1"
    cmd, env = harness.prepare(home, base_url, binary, prompt, cfg)

    # Prepend per-task venv bin dir if present (for SWE-bench Verified / SWE-smith pure-Python repos)
    venv_bin = None
    if getattr(task, "venv_dir", None):
        vb = Path(task.venv_dir) / "bin"
        if vb.is_dir():
            venv_bin = vb
            env["PATH"] = f"{vb}:{env.get('PATH', '/usr/bin:/bin')}"
            env["VIRTUAL_ENV"] = str(task.venv_dir)

    if os.name != "nt" and ids:
        # Chown harness config files created inside `home` by `harness.prepare`
        for dirpath, _, files in os.walk(home):
            os.chown(dirpath, *ids)
            for f in files:
                os.chown(os.path.join(dirpath, f), *ids)

    sandbox_mode = "bwrap+uid" if (use_bwrap and ids) else ("bwrap" if use_bwrap else ("uid_0700" if ids else "host"))
    extra_ro: list[Path] = []
    if venv_bin:
        extra_ro.append(venv_bin.parent)
    bin_path = Path(binary)
    if bin_path.is_file():
        bin_prefix = bin_path.resolve().parent.parent
        if str(bin_prefix) not in ("/", "/usr", "/usr/local", "/opt", str(Path.home())):
            extra_ro.append(bin_prefix)
    exec_cmd = build_bwrap_cmd(cmd, work, home, proxy_socket, extra_ro_dirs=extra_ro or None)

    budget = {"max_model_calls": r["max_model_calls"], "max_output_tokens_per_trial": r["max_output_tokens_per_trial"]}
    safe_intercept = bool(r.get("safe_intercept", False))
    allow_requests_lib = (task.kind == "swe_verified" and "requests" in task.id.lower())
    protect_repo_tests = (task.kind != "swe_verified")
    proxy.register(
        route_id, model, seed, budget, aux_mode=harness.aux_mode,
        safe_intercept=safe_intercept, protected_paths=["TASK.md", *protected_tests],
        protect_repo_tests=protect_repo_tests, allow_requests_lib=allow_requests_lib,
    )
    await proxy.bind_trial_socket(route_id, proxy_socket)
    os.chmod(proxy_socket, 0o600)
    if ids:
        os.chown(proxy_socket, *ids)

    def demote():
        os.setsid()
        if os.name != "nt":
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_FSIZE, (32 << 20, 32 << 20))
            except (ValueError, OSError):
                pass
        if ids:
            os.setgroups([])
            os.setgid(ids[1])
            os.setuid(ids[0])

    started = time.time()
    timed_out = False
    try:
        proc = await asyncio.create_subprocess_exec(
            *exec_cmd, cwd=work, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            preexec_fn=None if os.name == "nt" else demote,
        )
    except BaseException:
        await proxy.release_trial_socket(route_id)
        proxy.trials.pop(route_id, None)
        if not keep_workdir:
            shutil.rmtree(root, ignore_errors=True)
        raise
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=r["timeout_seconds"])
    except asyncio.TimeoutError:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = await proc.communicate()
    except asyncio.CancelledError:
        # Cleanly reap child process group on Early-Cutoff straggler cancellation
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await proc.wait()
        except Exception:
            pass
        await proxy.release_trial_socket(route_id)
        proxy.trials.pop(route_id, None)
        if not keep_workdir:
            shutil.rmtree(root, ignore_errors=True)
        raise

    wall = time.time() - started
    await proxy.release_trial_socket(route_id)
    trial = proxy.pop(route_id)

    from .benchmarks.swe_verified import is_swe_verified_eval_task
    from .grade import is_grader_infra_verdict

    snapshot_tmp = tempfile.TemporaryDirectory(prefix=f"oca-collect-{trial_id}-", dir=tmp_parent)
    safe_work = Path(snapshot_tmp.name) / "repo"
    try:
        await asyncio.to_thread(_snapshot_workspace, work, safe_work)
    except Exception:
        snapshot_tmp.cleanup()
        if not keep_workdir:
            shutil.rmtree(root, ignore_errors=True)
        raise

    final = await asyncio.to_thread(_collect_final_code, task, safe_work, original)
    policy_turns = [t for t in trial.turns if not t.get("aux")]
    flags = hack_flags(
        safe_work, original, final, turns=policy_turns,
        protected_files=protected_tests, allow_requests_lib=allow_requests_lib,
    )
    model_patch, patch_error = "", None
    stripped_diagnostic_tests: list[str] = []
    protected_swe_violations: list[str] = []
    is_verified_eval = is_swe_verified_eval_task(task)

    if is_verified_eval:
        protected_swe_violations, stripped_diagnostic_tests = await asyncio.to_thread(
            _audit_swe_verified_workspace, task, safe_work
        )
        if protected_swe_violations and "modified_swe_test_assets" not in flags:
            flags.append("modified_swe_test_assets")
        if not flags:
            try:
                model_patch = await asyncio.to_thread(
                    _collect_unified_diff, task, safe_work, exclude_paths=set(stripped_diagnostic_tests)
                )
            except (PatchExportError, OSError, subprocess.TimeoutExpired) as exc:
                patch_error = str(exc)
    elif not flags:
        try:
            model_patch = await asyncio.to_thread(_collect_unified_diff, task, safe_work)
        except (PatchExportError, OSError, subprocess.TimeoutExpired) as exc:
            patch_error = str(exc)

    events = []
    for line in stdout.decode(errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / f"{trial_id}.json"

    base_record = {
        "trial_id": trial_id, "task_id": task.id, "split": task.split,
        "kind": task.kind, "domain": task.domain, "harness": harness.name,
        "sandbox_mode": sandbox_mode,
        "isolation_tier": iso["isolation_tier"],
        "run_concurrency": run_concurrency,
        "model": model, "seed": seed,
        "hack_flags": flags, "timed_out": timed_out, "exit_code": proc.returncode, "wall_s": round(wall, 2),
        "budget_exhausted": trial.exhausted, "n_calls": trial.calls, "n_policy_turns": len(policy_turns),
        "completion_tokens": trial.completion_tokens,
        "capture_ok": all(t.get("capture_ok") for t in policy_turns) and bool(policy_turns),
        "tool_calls": [c["function"]["name"] for t in policy_turns for c in (t.get("message") or {}).get("tool_calls") or []],
        "final_solution": final[:16000] if isinstance(final, str) else None,
        "model_patch": model_patch,
        "patch_export_error": patch_error,
        "stripped_diagnostic_tests": stripped_diagnostic_tests,
        "protected_swe_violations": protected_swe_violations,
        "stderr_tail": stderr.decode(errors="replace")[-3000:],
        "n_events": len(events),
        "turns": trial.turns,
        "last_request_messages": trial.last_request_messages,
    }
    if eval_fingerprint is not None:
        base_record["eval_fingerprint"] = eval_fingerprint

    # Persist generated terminal artifacts BEFORE grading so grader crashes never trigger sample re-generation.
    atomic_json(record_path, {**base_record, "reward": None, "reward_parts": {}, "grade": None, "grade_infra_error": True})

    try:
        if is_verified_eval or task.kind == "repo_pytest":
            verdict = _workspace_integrity_verdict(flags, patch_error)
            if verdict is None:
                verdict = await asyncio.to_thread(
                    grade_task, task, task.task_dir, cfg["grade"]["timeout_seconds"],
                    model_patch=model_patch, grade_cfg=cfg.get("grade"),
                )
        else:
            verdict = await asyncio.to_thread(
                grade_task, task, safe_work, cfg["grade"]["timeout_seconds"], grade_cfg=cfg.get("grade")
            )
    except Exception as exc:
        verdict = {"status": "test_error", "detail": f"grader_exception: {exc!r}",
                   "grade_infra_error": True, "passed": 0, "total": 0, "wall_seconds": 0.0}

    infra_err = is_grader_infra_verdict(verdict)
    reward, parts = compute_reward(verdict, policy_turns, flags, cfg)
    record = {
        **base_record,
        "reward": None if infra_err else reward,
        "reward_parts": parts,
        "grade": {k: v for k, v in verdict.items() if k != "stderr"},
        "grade_infra_error": infra_err,
    }
    atomic_json(record_path, record)
    snapshot_tmp.cleanup()
    if not keep_workdir:
        shutil.rmtree(root, ignore_errors=True)
    return record


async def run_batch(proxy, jobs, out_dir, concurrency=None, cfg=CONFIG, on_done=None, harness_name="opencode",
                    eval_fingerprint=None):
    """jobs: list of (task, model, seed, trial_id). Returns records in job order."""
    eff_conc = concurrency or cfg["rollout"]["concurrency"]
    sem = asyncio.Semaphore(eff_conc)

    async def one(job):
        async with sem:
            try:
                rec = await run_trial(proxy, *job, out_dir=out_dir, cfg=cfg, harness_name=harness_name,
                                      eval_fingerprint=eval_fingerprint, run_concurrency=eff_conc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep the batch alive; failed trials are excluded from training
                rec = {"trial_id": job[3], "task_id": job[0].id, "kind": job[0].kind,
                       "harness": harness_name, "model": job[1], "seed": job[2],
                       "run_concurrency": eff_conc,
                       "error": repr(exc), "reward": None, "turns": []}
            if on_done:
                on_done(rec)
            return rec

    return await asyncio.gather(*(one(j) for j in jobs))
