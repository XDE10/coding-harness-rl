"""Trusted test runner and data-only calls into an isolated submission."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ISOLATED_GRADER_PROTOCOL = "isolated-json-pytest-v2"
ISOLATED_TESTS = "tests_isolated"
LEGACY_GRADING_ENV = "OCA_ALLOW_LEGACY_GRADING"
_MAX_MESSAGE = 1 << 20
_WORKER = Path(__file__).with_name("_grading_worker.py")


class IsolationUnavailable(RuntimeError):
    """The required grading boundary could not be established."""


def legacy_grading_enabled(allow_legacy=None):
    return os.environ.get(LEGACY_GRADING_ENV) == "1" if allow_legacy is None else allow_legacy is True


def has_isolated_suite(grader_dir):
    suite = Path(grader_dir) / ISOLATED_TESTS
    return suite.is_dir() and not suite.is_symlink()


def prepare_grading_config(cfg, tasks):
    """Lock run provenance to its grading mode and reject unsupported suites before rollout."""
    repo_tasks = [task for task in tasks if task.kind in ("repo_pytest", "swe_verified")]
    if not repo_tasks:
        return cfg
    allow_legacy = legacy_grading_enabled()
    missing = [task.id for task in repo_tasks if not has_isolated_suite(task.grader_dir)]
    if missing and not allow_legacy:
        raise ValueError(f"{len(missing)} task(s) need a trusted {ISOLATED_TESTS} suite; first: {missing[0]}. "
                         f"Use {LEGACY_GRADING_ENV}=1 only for trusted reproduction.")
    return {**cfg, "grade": {**cfg.get("grade", {}), "allow_legacy_grading": allow_legacy,
                             "isolated_protocol": ISOLATED_GRADER_PROTOCOL}}


def protected_paths_overlap(work_dir, grader_dir):
    work, grader = Path(work_dir).resolve(), Path(grader_dir).resolve()
    return grader.is_relative_to(work)


def _runtime_mounts(venv):
    mounts = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache") if Path(p).exists()]
    prefixes = [Path(sys.base_prefix).resolve()]
    python = Path(sys.executable).absolute()
    if venv:
        venv = Path(venv).resolve(strict=True)
        python = venv / "bin" / "python"
        config = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
        home = next((v.strip() for k, _, v in (line.partition("=") for line in config.splitlines())
                     if k.strip() == "home"), "")
        if not Path(home).is_absolute():
            raise IsolationUnavailable("Candidate virtualenv has no absolute Python home")
        prefixes.extend([Path(home).resolve().parent, venv])
    elif sys.prefix != sys.base_prefix:
        prefixes.append(Path(sys.prefix).resolve())
    for prefix in prefixes:
        if (len(prefix.parts) < 3 and prefix not in mounts) or prefix == Path.home().resolve():
            raise IsolationUnavailable("Candidate Python runtime would expose a broad host directory")
        if not any(prefix.is_relative_to(mount) for mount in mounts):
            mounts.append(prefix)
    if not python.is_file() or not any(python.resolve().is_relative_to(mount.resolve()) for mount in mounts):
        raise IsolationUnavailable("Candidate Python executable is outside the mounted runtime")
    return mounts, python


@dataclass(frozen=True)
class Submission:
    """Calls a candidate callable with JSON arguments and returns a data-only observation."""

    command: tuple[str, ...]
    deadline: float

    def call(self, module, function, /, *args, **kwargs):
        for name in (module, function):
            if not isinstance(name, str) or not all(part.isidentifier() for part in name.split(".")):
                raise ValueError("Module and callable must be dotted Python identifiers")
        request = json.dumps(dict(module=module, callable=function, args=args, kwargs=kwargs),
                             allow_nan=False).encode("utf-8")
        if len(request) > _MAX_MESSAGE:
            raise ValueError("Candidate request exceeds the message limit")
        timeout = self.deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Candidate grading deadline elapsed")
        with tempfile.TemporaryFile() as output:
            process = subprocess.run(self.command, input=request, stdout=output, stderr=subprocess.DEVNULL,
                                     timeout=timeout, check=False)
            if process.returncode:
                raise RuntimeError(f"Candidate worker failed (exit {process.returncode})")
            output.seek(0)
            raw = output.read(_MAX_MESSAGE + 1)
        if len(raw) > _MAX_MESSAGE:
            raise RuntimeError("Candidate response exceeds the message limit")
        response = json.loads(raw)
        try:
            # Reject non-finite numbers, including overflow of exponent notation.
            json.dumps(response, allow_nan=False)
        except ValueError as error:
            raise RuntimeError("Candidate response contains a non-finite number") from error
        if isinstance(response, dict) and set(response) == {"value"}:
            return response
        if (isinstance(response, dict) and set(response) == {"raises"}
                and isinstance(response["raises"], str) and response["raises"].isidentifier()):
            return response
        raise RuntimeError("Candidate returned an invalid response")


def make_submission(work_dir, hidden_dir, venv, timeout, cpu_limit, *, private_dir=None):
    bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
    if sys.platform != "linux" or not bwrap or not prlimit:
        raise IsolationUnavailable("Isolated grading requires Linux bubblewrap and prlimit")
    mounts, python = _runtime_mounts(venv)
    candidate = Path(work_dir).resolve(strict=True)
    hidden = Path(hidden_dir).resolve(strict=True)
    protected = [hidden] if private_dir is None else [hidden, Path(private_dir).resolve()]
    exposed = [p.resolve() for p in [*mounts, candidate]]
    if any(private.is_relative_to(mount) or mount.is_relative_to(private)
           for private in protected for mount in exposed):
        raise IsolationUnavailable("Candidate runtime and protected tests overlap")
    args = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
            "--uid", "65534", "--gid", "65534",
            "--new-session", "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp",
            "--proc", "/proc", "--dev", "/dev", "--size", str(32 << 20), "--tmpfs", "/tmp"]
    for mount in mounts:
        args.extend(["--ro-bind", str(mount), str(mount)])
    public_adapter = hidden.parent / "submission_adapter.py"
    if public_adapter.exists() or public_adapter.is_symlink():
        if not public_adapter.is_file() or public_adapter.is_symlink():
            raise IsolationUnavailable("Public submission adapter must be a regular file")
        args.extend(["--ro-bind", str(public_adapter), "/adapter.py"])
    args.extend(["--ro-bind", str(candidate), "/submission", "--ro-bind", str(_WORKER), "/worker.py",
                 "--chdir", "/submission", "--", prlimit, f"--cpu={math.ceil(cpu_limit)}",
                 f"--fsize={_MAX_MESSAGE}", f"--as={2 << 30}", "--nproc=64", "--core=0", "--",
                 str(python), "-I", "-B"])
    try:
        probe = subprocess.run([*args, "-c", "pass"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=min(timeout, 5), check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise IsolationUnavailable("Could not start the isolated candidate runtime") from error
    if probe.returncode:
        raise IsolationUnavailable("Could not establish the isolated candidate runtime")
    return Submission((*args, "/worker.py"), time.monotonic() + timeout)


def unavailable(detail):
    return {"status": "test_error", "detail": detail, "grade_infra_error": True,
            "grading_protocol": ISOLATED_GRADER_PROTOCOL, "passed": 0, "total": 0}


def grade_isolated_suite(tests, work_dir, timeout, *, venv=None, cpu_limit=None):
    started = time.monotonic()
    tests = Path(tests)
    if not tests.is_dir() or tests.is_symlink():
        result = unavailable(f"Missing trusted {ISOLATED_TESTS} suite")
    else:
        with tempfile.TemporaryDirectory(prefix="oca-grading-controller-") as tmp:
            result_file = Path(tmp) / "result.json"
            # The controller never imports from the candidate or its virtual environment.
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": tmp, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
            try:
                process = subprocess.run(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(tests.resolve()),
                     str(Path(work_dir).resolve()), str(venv or ""), str(timeout),
                     str(cpu_limit if cpu_limit is not None else timeout), str(result_file)],
                    cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, timeout=timeout, check=False,
                )
                if process.returncode == 0:
                    result = json.loads(result_file.read_text(encoding="utf-8"))
                else:
                    result = unavailable("Trusted grading controller failed")
            except subprocess.TimeoutExpired:
                result = {"status": "test_timeout", "passed": 0, "total": 0}
            except (OSError, ValueError):
                result = unavailable("Trusted grading controller did not return a verdict")
    return {**result, "grading_protocol": ISOLATED_GRADER_PROTOCOL,
            "wall_seconds": round(time.monotonic() - started, 3)}


def _run_controller(tests, work_dir, venv, timeout, cpu_limit):
    import pytest

    try:
        candidate = make_submission(work_dir, tests, venv, timeout, cpu_limit, private_dir=Path.cwd())
    except (IsolationUnavailable, OSError, ValueError):
        return unavailable("Could not establish the isolated candidate runtime")

    class Reports:
        def __init__(self):
            self.collected = []
            self.selected = []
            self.phases = {}
            self.invalid = False
            self.calls = 0

        def pytest_itemcollected(self, item):
            self.collected.append(item.nodeid)

        def pytest_collection_finish(self, session):
            self.selected = [item.nodeid for item in session.items]

        @pytest.fixture
        def submission(self):
            return self

        def call(self, module, function, /, *args, **kwargs):
            self.calls += 1
            return candidate.call(module, function, *args, **kwargs)

        def pytest_runtest_logreport(self, report):
            phases = self.phases.setdefault(report.nodeid, {})
            if (report.when not in ("setup", "call", "teardown") or report.when in phases
                    or report.outcome not in ("passed", "failed", "skipped")):
                self.invalid = True
                return
            phases[report.when] = report.outcome

        def verdicts(self):
            expected = set(self.collected)
            if (self.invalid or len(expected) != len(self.collected) or len(expected) != len(self.selected)
                    or expected != set(self.selected) or expected != self.phases.keys()):
                return None
            outcomes = []
            for phases in self.phases.values():
                setup, call, teardown = (phases.get(phase) for phase in ("setup", "call", "teardown"))
                if setup is None or teardown is None or (call is not None) != (setup == "passed"):
                    return None
                if "failed" in (setup, teardown):
                    outcomes.append("error")
                elif "skipped" in (setup, call, teardown):
                    outcomes.append("skipped")
                else:
                    outcomes.append(call)
            return outcomes

    reports = Reports()
    config = Path("pytest.ini")
    config.write_text("[pytest]\n", encoding="utf-8")
    code = pytest.main(["-c", str(config.resolve()), "--confcutdir", tests, "--basetemp", "pytest-tmp",
                        "-p", "no:cacheprovider", tests], plugins=[reports])
    if code not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED) or reports.calls == 0:
        return unavailable("Trusted suite could not run isolated submission calls")
    outcomes = reports.verdicts()
    if outcomes is None:
        return unavailable("Trusted suite returned incomplete or inconsistent test results")
    passed, failed, errors, skipped = (outcomes.count(name) for name in ("passed", "failed", "error", "skipped"))
    total = len(outcomes)
    if total == 0 or not passed and not failed:
        return unavailable("Trusted suite did not complete any scoring tests")
    status = "pass" if code == pytest.ExitCode.OK and passed == total else "fail"
    return {"status": status, "passed": passed, "total": total, "failed": failed, "errors": errors, "skipped": skipped}


if __name__ == "__main__":
    suite, repo, virtualenv, wall, cpu, output = sys.argv[1:]
    verdict = _run_controller(suite, repo, virtualenv or None, float(wall), float(cpu))
    Path(output).write_text(json.dumps(verdict), encoding="utf-8")
