"""Hidden-test grading in a mandatory bubblewrap sandbox (single_file + repo_pytest).

No Docker daemon required. Submitted Python receives only a copied workspace, read-only Python runtime,
private PID/IPC/network namespaces, tmpfs scratch space, no capabilities, and resource limits. Grading
fails closed with an infrastructure verdict when that boundary cannot be established.
For `repo_pytest`, the default controller also keeps trusted tests outside the submission interpreter.
"""
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from ._isolated_grading import (
    ISOLATED_TESTS, grade_isolated_suite, legacy_grading_enabled, protected_paths_overlap, unavailable,
)

MAX_SOURCE = 64 * 1024
MAX_GRADER_OUTPUT_BYTES = 16 << 20
_PIPE_CHUNK_BYTES = 64 << 10
WORKER = r'''
import contextlib, json, runpy, sys
def decode(v):
    if isinstance(v, list): return [decode(i) for i in v]
    if isinstance(v, dict):
        if set(v) == {"$float"}: return float(v["$float"])
        return {k: decode(i) for k, i in v.items()}
    return v
req = json.load(sys.stdin)
out = []
with contextlib.redirect_stdout(sys.stderr):
    fn = runpy.run_path(sys.argv[1])[req["function"]]
    for args in req["inputs"]:
        try: out.append({"value": fn(*decode(args))})
        except Exception as e: out.append({"raises": type(e).__name__})
print(json.dumps(out, ensure_ascii=True, allow_nan=False))
'''

_PYTEST_SUMMARY_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)")

_SANDBOX_WORK = "/workspace"
_SANDBOX_PYTHON = "/opt/oca-python"
_SANDBOX_READY = b"\x00oca-grader-sandbox-ready\x00\n"
_SANDBOX_RUNNER = r'''
import ctypes, os, resource, sys
cpu_seconds = int(sys.argv[1])
resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
try:
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
except (ValueError, OSError):
    pass
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
    raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
os.write(2, bytes.fromhex("006f63612d6772616465722d73616e64626f782d7265616479000a"))
os.execv(sys.argv[2], sys.argv[2:])
'''

class _OutputLimitExceeded(RuntimeError):
    pass


def _open_windows_kill_job():
    """Create a Windows Job Object that terminates every assigned process when closed."""
    import ctypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("read_operations", ctypes.c_ulonglong),
            ("write_operations", ctypes.c_ulonglong),
            ("other_operations", ctypes.c_ulonglong),
            ("read_bytes", ctypes.c_ulonglong),
            ("write_bytes", ctypes.c_ulonglong),
            ("other_bytes", ctypes.c_ulonglong),
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_longlong),
            ("per_job_time", ctypes.c_longlong),
            ("limit_flags", ctypes.c_ulong),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", ctypes.c_ulong),
            ("affinity", ctypes.c_size_t),
            ("priority_class", ctypes.c_ulong),
            ("scheduling_class", ctypes.c_ulong),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", _BasicLimits),
            ("io", _IoCounters),
            ("process_memory_limit", ctypes.c_size_t),
            ("job_memory_limit", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = _ExtendedLimits()
    limits.basic.limit_flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job)
        raise error
    return kernel32, job


def _assign_and_resume_windows_job(proc, job) -> None:
    """Assign a suspended process before it can create descendants, then resume it."""
    import ctypes

    kernel32, handle = job
    process_handle = ctypes.c_void_p(int(proc._handle))
    if not kernel32.AssignProcessToJobObject(handle, process_handle):
        raise ctypes.WinError(ctypes.get_last_error())
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    status = ntdll.NtResumeProcess(process_handle)
    if status < 0:
        raise OSError(f"NtResumeProcess failed with status 0x{status & 0xffffffff:08x}")


def _close_windows_job(job, *, terminate: bool) -> None:
    kernel32, handle = job
    if terminate:
        kernel32.TerminateJobObject(handle, 1)
    kernel32.CloseHandle(handle)


def _posix_process_group_has_live_members(pgid: int) -> bool:
    """Check for live group members while ignoring already-dead Linux zombies."""
    proc_root = Path("/proc")
    if sys.platform.startswith("linux") and proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="ascii", errors="replace")
                fields = stat[stat.rfind(")") + 2:].split()
                if int(fields[2]) == pgid and fields[0] != "Z":
                    return True
            except (FileNotFoundError, PermissionError, ValueError, IndexError):
                continue
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_process_tree(proc, windows_job) -> None:
    """Destroy and reap the complete supervisor boundary, including surviving descendants."""
    cleanup_error = None
    if os.name == "nt":
        if windows_job is not None:
            kernel32, handle = windows_job
            if not kernel32.TerminateJobObject(handle, 1) and proc.poll() is None:
                cleanup_error = OSError("failed to terminate grader Job Object")
                proc.kill()
        elif proc.poll() is None:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            cleanup_error = exc
            if proc.poll() is None:
                proc.kill()

    try:
        proc.wait()
    except BaseException as exc:
        cleanup_error = cleanup_error or exc
    finally:
        if windows_job is not None:
            _close_windows_job(windows_job, terminate=False)

    if os.name != "nt" and cleanup_error is None:
        for _ in range(20):
            if not _posix_process_group_has_live_members(proc.pid):
                break
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            cleanup_error = RuntimeError("grader process group survived cleanup")
    if cleanup_error is not None:
        raise cleanup_error


def _run_supervised(cmd, *, input=None, timeout, cwd, env, preexec_fn=None):
    """Run a grader with bounded pipes and unconditional process-tree cleanup."""
    stdout = bytearray()
    stderr = bytearray()
    output_limit_hit = threading.Event()
    reader_errors = []

    def drain(pipe, sink):
        try:
            while True:
                chunk = pipe.read(_PIPE_CHUNK_BYTES)
                if not chunk:
                    break
                remaining = MAX_GRADER_OUTPUT_BYTES - len(sink)
                if len(chunk) > remaining:
                    if remaining > 0:
                        sink.extend(chunk[:remaining])
                    output_limit_hit.set()
                    break
                sink.extend(chunk)
        except (OSError, ValueError) as exc:
            reader_errors.append(exc)
            output_limit_hit.set()

    windows_job = _open_windows_kill_job() if os.name == "nt" else None
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000004  # CREATE_SUSPENDED
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if input is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            preexec_fn=preexec_fn,
            start_new_session=os.name != "nt",
            creationflags=creationflags,
        )
    except BaseException:
        if windows_job is not None:
            _close_windows_job(windows_job, terminate=False)
        raise

    try:
        if windows_job is not None:
            _assign_and_resume_windows_job(proc, windows_job)
    except BaseException:
        _stop_process_tree(proc, windows_job)
        raise

    readers = []
    started_readers = []
    writer = None
    writer_started = False
    timed_out = False
    try:
        readers = [
            threading.Thread(target=drain, args=(proc.stdout, stdout), daemon=True),
            threading.Thread(target=drain, args=(proc.stderr, stderr), daemon=True),
        ]
        for thread in readers:
            thread.start()
            started_readers.append(thread)

        def write_input():
            try:
                if proc.stdin is not None:
                    proc.stdin.write(input)
                    proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass

        if input is not None:
            writer = threading.Thread(target=write_input, daemon=True)
            writer.start()
            writer_started = True

        deadline = time.monotonic() + timeout
        while proc.poll() is None and not output_limit_hit.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            output_limit_hit.wait(min(remaining, 0.05))
    finally:
        try:
            _stop_process_tree(proc, windows_job)
        finally:
            for thread in started_readers:
                thread.join(timeout=1)
            if writer_started:
                writer.join(timeout=1)
            for pipe in (proc.stdout, proc.stderr, proc.stdin):
                if pipe is not None:
                    pipe.close()
            if (any(thread.is_alive() for thread in started_readers)
                    or (writer_started and writer.is_alive())):
                raise RuntimeError("grader pipe threads survived process cleanup")

    if reader_errors:
        raise RuntimeError("failed to drain grader output") from reader_errors[0]
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output=bytes(stdout), stderr=bytes(stderr))
    if output_limit_hit.is_set():
        raise _OutputLimitExceeded(f"grader output exceeded {MAX_GRADER_OUTPUT_BYTES} bytes per stream")
    return subprocess.CompletedProcess(cmd, proc.returncode, bytes(stdout), bytes(stderr))


def _limits(cpu_seconds: int):
    def apply():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except (ValueError, OSError):
            pass
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
    return apply


class GraderSandboxUnavailable(RuntimeError):
    """Raised when the mandatory grader isolation boundary cannot be established."""


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _grader_runtime_roots() -> list[Path]:
    """Return only the system/runtime trees needed to start the selected Python interpreter."""
    candidates = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64", "/sbin")]
    candidates += [Path(sys.base_prefix), Path(sys.base_exec_prefix)]

    roots: list[Path] = []
    for candidate in candidates:
        try:
            root = candidate.absolute()
            exists = root.is_dir()
        except OSError:
            continue
        if root == Path("/") or not exists:
            continue
        # Keep lexical aliases such as /lib64 even when they resolve beneath /usr; ELF loaders use them.
        if any(root == existing or _is_within(root, existing) for existing in roots):
            continue
        roots = [existing for existing in roots if not _is_within(existing, root)]
        roots.append(root)
    return roots


def _run_in_grader_sandbox(
    py_exe: str | Path,
    python_args: list[str],
    *,
    workspace: Path,
    env: dict[str, str],
    timeout: int,
    cpu_seconds: int,
    input_data: bytes | None = None,
    venv_dir: str | Path | None = None,
) -> subprocess.CompletedProcess:
    """Run untrusted Python in a fresh, fail-closed bubblewrap security boundary."""
    if not sys.platform.startswith("linux"):
        raise GraderSandboxUnavailable("Linux is required for isolated grading")
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise GraderSandboxUnavailable("bubblewrap is not installed")

    workspace = Path(workspace).resolve(strict=True)
    host_python = Path(py_exe).absolute()
    if not host_python.is_file():
        raise GraderSandboxUnavailable(f"Python interpreter is unavailable: {host_python}")

    python_bundle = None
    bundle_python = None
    if venv_dir:
        lexical = Path(venv_dir).absolute()
        candidate = lexical.resolve(strict=True)
        if _is_within(host_python, lexical):
            python_bundle = candidate
            bundle_python = host_python.relative_to(lexical)
        elif _is_within(host_python, candidate):
            python_bundle = candidate
            bundle_python = host_python.relative_to(candidate)
    if python_bundle is None and sys.prefix != sys.base_prefix:
        lexical = Path(sys.prefix).absolute()
        candidate = lexical.resolve(strict=True)
        if _is_within(host_python, lexical):
            python_bundle = candidate
            bundle_python = host_python.relative_to(lexical)
        elif _is_within(host_python, candidate):
            python_bundle = candidate
            bundle_python = host_python.relative_to(candidate)
    if python_bundle == Path("/"):
        raise GraderSandboxUnavailable("refusing to mount the host root as a Python environment")

    runtime_roots = _grader_runtime_roots()
    resolved_python = host_python.resolve(strict=True)
    interpreter_available = any(_is_within(resolved_python, root.resolve()) for root in runtime_roots)
    if python_bundle is not None:
        interpreter_available = interpreter_available or _is_within(resolved_python, python_bundle)
    if not interpreter_available:
        raise GraderSandboxUnavailable("Python interpreter is outside the approved runtime roots")

    sandbox_python = str(host_python)
    args = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-net",
        "--unshare-uts",
        "--uid", "0",
        "--gid", "0",
        "--hostname", "oca-grader",
        "--cap-drop", "ALL",
    ]
    for runtime_root in runtime_roots:
        args += ["--ro-bind", str(runtime_root), str(runtime_root)]
    for host_file in (
        "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
        "/etc/passwd", "/etc/group", "/etc/nsswitch.conf",
    ):
        if os.path.exists(host_file):
            args += ["--ro-bind", host_file, host_file]
    if python_bundle is not None:
        args += ["--ro-bind", str(python_bundle), _SANDBOX_PYTHON]
        sandbox_python = str(Path(_SANDBOX_PYTHON) / bundle_python)
    args += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--dir", "/home",
        "--dir", "/home/grader",
        "--dir", "/var",
        "--tmpfs", "/var/tmp",
        "--bind", str(workspace), _SANDBOX_WORK,
        "--chdir", _SANDBOX_WORK,
        "--",
        sandbox_python, "-I", "-B", "-c", _SANDBOX_RUNNER,
        str(cpu_seconds), sandbox_python, *python_args,
    ]
    child_env = dict(env)
    child_env.update({
        "HOME": "/home/grader",
        "TMPDIR": "/tmp",
        "PATH": f"{Path(sandbox_python).parent}:/usr/local/bin:/usr/bin:/bin",
    })
    if python_bundle is not None:
        child_env["VIRTUAL_ENV"] = _SANDBOX_PYTHON
    else:
        child_env.pop("VIRTUAL_ENV", None)

    try:
        proc = _run_supervised(
            args,
            input=input_data,
            timeout=timeout,
            cwd="/",
            env=child_env,
        )
    except subprocess.TimeoutExpired:
        raise
    except _OutputLimitExceeded:
        raise
    except OSError as exc:
        raise GraderSandboxUnavailable(str(exc)) from exc
    if _SANDBOX_READY not in proc.stderr:
        detail = proc.stderr.decode(errors="replace")[-500:].strip()
        raise GraderSandboxUnavailable(detail or f"bubblewrap exited with status {proc.returncode}")
    stderr = proc.stderr.replace(_SANDBOX_READY, b"", 1)
    return subprocess.CompletedProcess(proc.args, proc.returncode, proc.stdout, stderr)


def _result(status, started, **extra):
    return {"status": status, "wall_seconds": round(time.monotonic() - started, 3), **extra}


def grade_source(grader_dir: Path, source: str, timeout=10):
    started = time.monotonic()
    spec = json.loads((Path(grader_dir) / "cases.json").read_text(encoding="utf-8"))
    cases = spec["cases"]
    if len(source.encode()) > MAX_SOURCE:
        return _result("test_error", started, detail="submission too large", passed=0, total=len(cases))
    request = json.dumps({"function": spec["function"], "inputs": [c["args"] for c in cases]}).encode()
    with tempfile.TemporaryDirectory(prefix="oca-grade-") as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(source, encoding="utf-8")
        try:
            proc = _run_in_grader_sandbox(
                sys.executable,
                ["-I", "-B", "-c", WORKER, f"{_SANDBOX_WORK}/solution.py"],
                workspace=Path(tmp), env={}, timeout=timeout, cpu_seconds=timeout, input_data=request,
            )
        except subprocess.TimeoutExpired:
            return _result("test_timeout", started, passed=0, total=len(cases))
        except _OutputLimitExceeded:
            return _result("test_error", started, detail="grader output limit exceeded",
                           passed=0, total=len(cases))
        except GraderSandboxUnavailable as exc:
            return _result("test_error", started, detail=f"grader sandbox unavailable: {exc}",
                           grade_infra_error=True, passed=0, total=len(cases))
    out, err = proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace")[-2000:]
    if proc.returncode:
        return _result("test_error", started, detail=f"exit {proc.returncode}", stderr=err, passed=0, total=len(cases))
    try:
        observed = json.loads(out)
        assert isinstance(observed, list) and len(observed) == len(cases)
    except (ValueError, AssertionError):
        return _result("test_error", started, detail="bad worker output", stderr=err, passed=0, total=len(cases))
    outcomes = []
    for case, actual in zip(cases, observed):
        expected = {k: case[k] for k in ("raises", "value") if k in case}
        ok = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        outcomes.append({"id": case["id"], "status": "pass" if ok else "fail"})
    passed = sum(o["status"] == "pass" for o in outcomes)
    status = "pass" if passed == len(cases) else "fail"
    return _result(status, started, passed=passed, total=len(cases), cases=outcomes)


def grade_file(grader_dir: Path, solution: Path, timeout=10):
    solution = Path(solution)
    if solution.is_symlink() or not solution.is_file():
        return {"status": "test_error", "detail": "solution.py missing or not a regular file", "passed": 0, "total": 0}
    return grade_source(grader_dir, solution.read_text(encoding="utf-8", errors="replace"), timeout)


def _safe_copy_tree(src: Path, dst: Path):
    """Copy a workspace tree while rejecting symlinks and skipping caches."""
    src = Path(src)
    dst = Path(dst)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git", ".venv")]
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            sp = Path(root) / f
            if sp.is_symlink() or not sp.is_file():
                continue
            shutil.copy2(sp, dst / rel / f)


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for ln in reversed(lines[-8:]):
        hits = _PYTEST_SUMMARY_RE.findall(ln)
        if hits:
            for num_s, label in hits:
                key = "error" if label.startswith("error") else ("passed" if label == "passed" else ("failed" if label == "failed" else "skipped"))
                counts[key] += int(num_s)
            break
    return counts


def grade_repo(grader_dir: Path, work_dir: Path, timeout: int = 15, tests_subdir: str = "tests_hidden",
               venv_dir: Path | str | None = None, model_patch: str | None = None, *,
               allow_legacy: bool | None = None):
    """Grade a repository or an exact persisted patch against trusted tests."""
    started = time.monotonic()
    grader_dir, work_dir = Path(grader_dir), Path(work_dir)
    isolated = grader_dir / ISOLATED_TESTS
    use_isolated = isolated.exists() or isolated.is_symlink() or not legacy_grading_enabled(allow_legacy)
    if use_isolated:
        if not isolated.is_dir() or isolated.is_symlink():
            return grade_isolated_suite(isolated, work_dir, timeout, venv=venv_dir)
        if protected_paths_overlap(work_dir, grader_dir):
            return unavailable("Submission contains the protected grader directory")
    hidden_src = grader_dir / tests_subdir
    if not use_isolated and not hidden_src.is_dir():
        return _result("test_error", started, detail=f"missing {tests_subdir}", passed=0, total=0)
    if not work_dir.is_dir():
        return _result("test_error", started, detail="missing work_dir", passed=0, total=0)

    with tempfile.TemporaryDirectory(prefix="oca-repo-grade-") as tmp:
        tmp_p = Path(tmp)
        _safe_copy_tree(work_dir, tmp_p)
        if model_patch is not None and model_patch.strip():
            from .benchmarks.swe_verified import apply_patch_in_dir
            ok_patch, err_patch = apply_patch_in_dir(tmp_p, model_patch)
            if not ok_patch:
                return _result("fail", started, detail=f"model_patch failed: {err_patch}", passed=0, total=0)
        if use_isolated:
            return grade_isolated_suite(isolated, tmp_p, timeout, venv=venv_dir)
        hidden_dst = tmp_p / "_oca_hidden_tests"
        shutil.copytree(hidden_src, hidden_dst)
        py_paths = [_SANDBOX_WORK]
        if (tmp_p / "src").is_dir():
            py_paths.insert(0, f"{_SANDBOX_WORK}/src")
        env = {
            "PYTHONPATH": ":".join(py_paths),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not venv_dir:
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        py_exe = sys.executable
        sandbox_venv = None
        if venv_dir:
            cand = Path(venv_dir) / "bin/python"
            if cand.is_file():
                py_exe = str(cand)
                sandbox_venv = venv_dir

        cmd = ["-B", "-m", "pytest", "-q", "--tb=short",
               "-o", "cache_dir=/tmp/oca_pytest_cache_unused", "-p", "no:cacheprovider",
               f"{_SANDBOX_WORK}/_oca_hidden_tests"]
        try:
            proc = _run_in_grader_sandbox(
                py_exe, cmd, workspace=tmp_p, env=env, timeout=timeout, cpu_seconds=timeout,
                venv_dir=sandbox_venv,
            )
        except subprocess.TimeoutExpired:
            return _result("test_timeout", started, passed=0, total=0)
        except _OutputLimitExceeded:
            return _result("test_error", started, detail="grader output limit exceeded", passed=0, total=0)
        except GraderSandboxUnavailable as exc:
            return _result("test_error", started, detail=f"grader sandbox unavailable: {exc}",
                           grade_infra_error=True, passed=0, total=0)

    out = proc.stdout.decode(errors="replace")
    err = proc.stderr.decode(errors="replace")[-2000:]
    counts = _parse_pytest_counts(out + "\n" + err)
    passed = counts["passed"]
    total = counts["passed"] + counts["failed"] + counts["error"]
    if proc.returncode == 0 and total > 0 and passed == total:
        status = "pass"
    elif total == 0 or counts["error"] > 0 and passed == 0 and counts["failed"] == 0:
        status = "test_error"
    else:
        status = "fail"
    return _result(status, started, passed=passed, total=total,
                   failed=counts["failed"], errors=counts["error"],
                   stdout_tail=out[-1500:], stderr=err)


_GRADER_INFRA_DETAILS = (
    "missing swe_spec.json",
    "test_patch failed:",
    "gold patch failed:",
    "missing tests_hidden",
    "missing work_dir",
    "no django test labels",
    "no pytest targets",
    "bare test names without test_files",
    "grader sandbox unavailable:",
    "grader_exception:",
)


def is_grader_infra_verdict(verdict: dict | None) -> bool:
    """True when a grade verdict reflects grader/harness infrastructure failure rather than model failure."""
    if not isinstance(verdict, dict):
        return True
    if verdict.get("grade_infra_error"):
        return True
    if verdict.get("status") == "test_error":
        detail = str(verdict.get("detail") or "")
        return any(detail.startswith(pref) for pref in _GRADER_INFRA_DETAILS)
    return False


def grade_task(task, work_dir: Path, timeout: int = 15, *, cpu_limit: int | None = None,
               model_patch: str | None = None, grade_cfg: dict | None = None):
    kind = getattr(task, "kind", "single_file")
    allow_legacy = (grade_cfg or {}).get("allow_legacy_grading")
    if kind == "swe_verified":
        from .benchmarks.swe_verified import grade_swe_workspace, resolve_swe_task_protocol
        _, wall_t, cpu_t = resolve_swe_task_protocol(task, grade_cfg, fallback_timeout=timeout)
        if cpu_limit is not None:
            cpu_t = cpu_limit
        return grade_swe_workspace(task, work_dir, timeout=wall_t, cpu_limit=cpu_t,
                                   model_patch=model_patch, allow_legacy=allow_legacy)
    if kind == "repo_pytest":
        return grade_repo(
            task.grader_dir, work_dir, timeout=timeout, venv_dir=getattr(task, "venv_dir", None),
            model_patch=model_patch, allow_legacy=allow_legacy,
        )
    return grade_file(task.grader_dir, Path(work_dir) / "solution.py", timeout=timeout)


def controls(tasks, timeout=15):
    """Verify original=fail / reference=pass / partial=fail for every task (single_file or repo_pytest)."""
    rows = []
    for t in tasks:
        row = {"task": t.id, "kind": t.kind}
        if t.kind == "repo_pytest":
            for variant, path in (("original", t.task_dir),
                                  ("reference", t.grader_dir / "reference"),
                                  ("partial", t.grader_dir / "partial")):
                row[variant] = grade_repo(t.grader_dir, path, timeout, allow_legacy=True)["status"]
        else:
            for variant, path in (("original", t.task_dir / "solution.py"),
                                  ("reference", t.grader_dir / "reference.py"),
                                  ("partial", t.grader_dir / "partial.py")):
                row[variant] = grade_file(t.grader_dir, path, timeout)["status"]
        row["ok"] = (row["original"], row["reference"], row["partial"]) == ("fail", "pass", "fail")
        rows.append(row)
    return rows


if __name__ == "__main__":
    from .tasks import load
    results = controls(load())
    for r in results:
        print(f"{r['task']:32} {r['kind']:11} {r['original']:10} {r['reference']:10} {r['partial']:10} {'OK' if r['ok'] else 'BAD'}")
    print(f"{sum(r['ok'] for r in results)}/{len(results)} tasks valid")
    raise SystemExit(0 if all(r["ok"] for r in results) else 1)
