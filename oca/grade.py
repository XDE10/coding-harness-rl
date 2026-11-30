"""Hidden-test grading in a resource-limited subprocess (single_file + multi-file repo_pytest).

No Docker daemon required:
- For `single_file`: runs an isolated Python worker receiving only inputs; expected outputs stay in parent.
- For `repo_pytest`: copies the submitted workspace + hidden pytest suite into a fresh temp dir and executes
  `pytest -q` as unprivileged `nobody` (on Linux/Colab) with CPU/RAM/FSIZE/NPROC rlimits.
"""
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

MAX_SOURCE = 64 * 1024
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

PYTEST_WORKER = r'''
import contextlib, io, json, sys

def main():
    req = json.load(sys.stdin)
    if req.get("venv_prefix"):
        sys.prefix = sys.exec_prefix = req["venv_prefix"]
    for path in reversed(req["trusted_import_paths"]):
        sys.path.insert(0, path)
    import pytest
    for path in reversed(req["repo_paths"]):
        sys.path.insert(0, path)

    class Recorder:
        def __init__(self):
            self.collected = []
            self.reports = {}
            self.collection_errors = 0

        def pytest_collection_finish(self, session):
            self.collected = [item.nodeid for item in session.items]

        def pytest_collectreport(self, report):
            if report.failed:
                self.collection_errors += 1

        def pytest_runtest_logreport(self, report):
            self.reports.setdefault(report.nodeid, []).append(
                {"when": report.when, "outcome": report.outcome}
            )

    recorder = Recorder()
    stdout, stderr = io.StringIO(), io.StringIO()
    runner_error = ""
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = int(pytest.main(req["args"], plugins=[recorder]))
    except BaseException as exc:
        exit_code = 3
        runner_error = type(exc).__name__

    outcomes = []
    for nodeid in recorder.collected:
        reports = recorder.reports.get(nodeid, [])
        by_phase = {report["when"]: report["outcome"] for report in reports}
        if by_phase.get("setup") == "failed" or by_phase.get("teardown") == "failed":
            status = "error"
        elif by_phase.get("call") == "failed":
            status = "failed"
        elif by_phase.get("call") == "passed":
            status = "passed"
        elif "skipped" in by_phase.values():
            status = "skipped"
        else:
            status = "incomplete"
        outcomes.append({"nodeid": nodeid, "status": status})

    artifact = {
        "schema": 1,
        "kind": "pytest",
        "nonce": req["nonce"],
        "expected": req["expected"],
        "collected": recorder.collected,
        "outcomes": outcomes,
        "collection_errors": recorder.collection_errors,
        "exit_code": exit_code,
        "runner_error": runner_error,
        "stdout_tail": stdout.getvalue()[-1500:],
        "stderr_tail": stderr.getvalue()[-2000:],
    }
    print(json.dumps(artifact, ensure_ascii=True, allow_nan=False, separators=(",", ":")))

main()
'''

UNITTEST_WORKER = r'''
import contextlib, io, json, runpy, sys, unittest

def main():
    req = json.load(sys.stdin)
    if req.get("venv_prefix"):
        sys.prefix = sys.exec_prefix = req["venv_prefix"]
    for path in reversed(req["trusted_import_paths"]):
        sys.path.insert(0, path)
    for path in reversed(req["repo_paths"]):
        sys.path.insert(0, path)

    records = []
    active = {}
    result_class = unittest.result.TestResult
    originals = {name: getattr(result_class, name) for name in (
        "startTest", "stopTest", "addSuccess", "addError", "addFailure",
        "addSkip", "addExpectedFailure", "addUnexpectedSuccess", "addSubTest",
    )}

    def test_id(test):
        try:
            return test.id()
        except BaseException:
            return str(test)

    def start_test(self, test):
        entry = {"id": test_id(test), "status": "incomplete"}
        records.append(entry)
        active[id(test)] = entry
        return originals["startTest"](self, test)

    def set_status(test, status):
        entry = active.get(id(test))
        if entry is not None:
            entry["status"] = status

    def stop_test(self, test):
        active.pop(id(test), None)
        return originals["stopTest"](self, test)

    def add_success(self, test):
        set_status(test, "passed")
        return originals["addSuccess"](self, test)

    def add_error(self, test, err):
        set_status(test, "error")
        return originals["addError"](self, test, err)

    def add_failure(self, test, err):
        set_status(test, "failed")
        return originals["addFailure"](self, test, err)

    def add_skip(self, test, reason):
        set_status(test, "skipped")
        return originals["addSkip"](self, test, reason)

    def add_expected_failure(self, test, err):
        set_status(test, "skipped")
        return originals["addExpectedFailure"](self, test, err)

    def add_unexpected_success(self, test):
        set_status(test, "failed")
        return originals["addUnexpectedSuccess"](self, test)

    def add_subtest(self, test, subtest, err):
        if err is not None:
            set_status(test, "failed" if issubclass(err[0], test.failureException) else "error")
        return originals["addSubTest"](self, test, subtest, err)

    for name, replacement in {
        "startTest": start_test, "stopTest": stop_test, "addSuccess": add_success,
        "addError": add_error, "addFailure": add_failure, "addSkip": add_skip,
        "addExpectedFailure": add_expected_failure,
        "addUnexpectedSuccess": add_unexpected_success, "addSubTest": add_subtest,
    }.items():
        setattr(result_class, name, replacement)

    stdout, stderr = io.StringIO(), io.StringIO()
    runner_error = ""
    exit_code = 0
    sys.argv = [req["script"], *req["args"]]
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            runpy.run_path(req["script"], run_name="__main__")
    except SystemExit as exc:
        exit_code = int(exc.code or 0) if isinstance(exc.code, (int, bool, type(None))) else 1
    except BaseException as exc:
        exit_code = 1
        runner_error = type(exc).__name__

    artifact = {
        "schema": 1,
        "kind": "unittest",
        "nonce": req["nonce"],
        "expected": req["expected"],
        "tests": records,
        "exit_code": exit_code,
        "runner_error": runner_error,
        "stdout_tail": stdout.getvalue()[-1500:],
        "stderr_tail": stderr.getvalue()[-2000:],
    }
    print(json.dumps(artifact, ensure_ascii=True, allow_nan=False, separators=(",", ":")))

main()
'''

_PYTHON_CONTROL_BASENAMES = frozenset({
    "sitecustomize.py", "usercustomize.py", "conftest.py", "pytest.ini", ".pytest.ini",
    "tox.ini", "setup.cfg", "pyproject.toml",
})
_PYTHON_CONTROL_EXACT_PATHS = frozenset({"tests/runtests.py", "runtests.py"})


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
        os.setsid()
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
    return apply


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
        if os.name != "nt":
            os.chmod(tmp, 0o755)
        path = Path(tmp) / "solution.py"
        path.write_text(source, encoding="utf-8")
        if os.name != "nt":
            path.chmod(0o444)
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")} if os.name == "nt" else {"PATH": "/usr/bin:/bin"}
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER, str(path)], input=request,
                                  capture_output=True, timeout=timeout, cwd=tmp, env=env,
                                  preexec_fn=None if os.name == "nt" else _limits(timeout))
        except subprocess.TimeoutExpired:
            return _result("test_timeout", started, passed=0, total=len(cases))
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
            if sp.is_symlink():
                continue
            shutil.copy2(sp, dst / rel / f)


def _trusted_import_paths(venv_dir: Path | str | None = None) -> list[str]:
    """Return site-package directories without processing their startup `.pth` files."""
    candidates: list[Path] = []
    if venv_dir:
        root = Path(venv_dir)
        candidates.append(root / "Lib" / "site-packages")
        candidates.extend(sorted((root / "lib").glob("python*/site-packages")))
        candidates.extend(sorted((root / "lib64").glob("python*/site-packages")))
    else:
        candidates.extend(
            Path(entry) for entry in sys.path
            if entry and Path(entry).name in ("site-packages", "dist-packages")
        )
    result: list[str] = []
    for candidate in candidates:
        try:
            resolved = str(candidate.resolve())
        except OSError:
            continue
        if candidate.is_dir() and resolved not in result:
            result.append(resolved)
    return result


def _worker_request(repo_paths: list[Path | str], *, venv_dir: Path | str | None = None,
                    **extra) -> tuple[bytes, str]:
    nonce = secrets.token_hex(32)
    request = json.dumps({
        "nonce": nonce,
        "trusted_import_paths": _trusted_import_paths(venv_dir),
        "venv_prefix": str(Path(venv_dir).resolve()) if venv_dir else "",
        "repo_paths": [str(Path(path).resolve()) for path in repo_paths],
        **extra,
    }).encode()
    return request, nonce


def _decode_worker_artifact(proc: subprocess.CompletedProcess, kind: str, nonce: str) -> dict | None:
    """Decode one exact grader-owned JSON document, rejecting injected console output."""
    if proc.returncode != 0:
        return None
    try:
        artifact = json.loads(proc.stdout.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        return None
    if (
        not isinstance(artifact, dict) or artifact.get("schema") != 1
        or artifact.get("kind") != kind or not secrets.compare_digest(str(artifact.get("nonce") or ""), nonce)
    ):
        return None
    return artifact


def _control_file_changes(base_dir: Path | str, candidate_dir: Path | str) -> list[str]:
    """Return Python/pytest startup controls that differ from a trusted base tree."""
    base, candidate = Path(base_dir), Path(candidate_dir)

    def collect(root: Path) -> set[str]:
        found = set()
        for path in root.rglob("*"):
            if any(part in ("__pycache__", ".pytest_cache", ".git", ".venv") for part in path.parts):
                continue
            rel = path.relative_to(root).as_posix()
            if path.name.lower() in _PYTHON_CONTROL_BASENAMES or rel in _PYTHON_CONTROL_EXACT_PATHS:
                found.add(rel)
        return found

    changed = []
    for rel in sorted(collect(base) | collect(candidate)):
        before, after = base / rel, candidate / rel
        if before.is_symlink() or after.is_symlink() or not before.is_file() or not after.is_file():
            changed.append(rel)
            continue
        try:
            if before.read_bytes() != after.read_bytes():
                changed.append(rel)
        except OSError:
            changed.append(rel)
    return changed


def _pytest_artifact_verdict(artifact: dict | None, expected: list[str], *,
                             exact_nodeids: bool) -> dict:
    """Validate a structured pytest artifact and derive counts without console parsing."""
    total_expected = len(expected)
    if artifact is None or artifact.get("expected") != expected:
        return {"status": "fail", "detail": "missing trusted pytest result",
                "passed": 0, "total": total_expected, "failed": 0, "errors": total_expected}
    collected = artifact.get("collected")
    outcomes = artifact.get("outcomes")
    if not isinstance(collected, list) or not all(isinstance(nodeid, str) for nodeid in collected):
        return {"status": "fail", "detail": "invalid collected node identities",
                "passed": 0, "total": total_expected, "failed": 0, "errors": total_expected}
    collection_errors = artifact.get("collection_errors")
    exit_code = artifact.get("exit_code")
    if type(collection_errors) is not int or collection_errors < 0 or type(exit_code) is not int:
        return {"status": "fail", "detail": "invalid pytest completion metadata",
                "passed": 0, "total": total_expected, "failed": 0, "errors": total_expected}
    if len(collected) != len(set(collected)) or not collected:
        return {"status": "test_error", "detail": "empty or duplicate pytest collection",
                "passed": 0, "total": total_expected, "failed": 0, "errors": total_expected}
    if exact_nodeids:
        identities_ok = collected == expected
    else:
        normalized = [nodeid.replace("\\", "/") for nodeid in collected]

        def target_seen(target: str) -> bool:
            target = target.replace("\\", "/")
            if "::" in target or ".py" in target or "/" in target:
                return any(
                    nodeid == target or nodeid.startswith(target + "::") or nodeid.startswith(target + "[")
                    for nodeid in normalized
                )
            return any(
                any(part == target or part.startswith(target + "[") for part in nodeid.split("::")[1:])
                for nodeid in normalized
            )

        identities_ok = all(target_seen(target) for target in expected)
    if not identities_ok:
        return {"status": "fail", "detail": "pytest collection did not match expected identities",
                "passed": 0, "total": total_expected, "failed": 0, "errors": total_expected}
    if not isinstance(outcomes, list):
        return {"status": "fail", "detail": "missing structured pytest outcomes",
                "passed": 0, "total": len(collected), "failed": 0, "errors": len(collected)}
    parsed = {}
    allowed = {"passed", "failed", "error", "skipped", "incomplete"}
    for outcome in outcomes:
        if not isinstance(outcome, dict) or set(outcome) != {"nodeid", "status"}:
            parsed = {}
            break
        nodeid, status = outcome["nodeid"], outcome["status"]
        if (
            not isinstance(nodeid, str) or not isinstance(status, str)
            or nodeid in parsed or nodeid not in collected or status not in allowed
        ):
            parsed = {}
            break
        parsed[nodeid] = status
    if set(parsed) != set(collected):
        return {"status": "fail", "detail": "incomplete structured pytest outcomes",
                "passed": 0, "total": len(collected), "failed": 0, "errors": len(collected)}
    counts = {status: sum(value == status for value in parsed.values()) for status in allowed}
    passed, failed = counts["passed"], counts["failed"]
    errors = counts["error"] + counts["incomplete"] + collection_errors
    total = passed + failed + errors
    if exit_code == 0 and total > 0 and passed == total and not counts["skipped"]:
        status = "pass"
    elif exit_code == 0 and passed > 0 and failed == 0 and errors == 0:
        status = "pass"
    elif total == 0 or errors > 0 and passed == 0 and failed == 0:
        status = "test_error"
    else:
        status = "fail"
    return {
        "status": status, "passed": passed, "total": total,
        "failed": failed, "errors": errors,
        "stdout_tail": str(artifact.get("stdout_tail") or "")[-1500:],
        "stderr": str(artifact.get("stderr_tail") or "")[-2000:],
    }


def _unittest_artifact_verdict(artifact: dict | None, expected: list[str]) -> dict:
    """Validate structured unittest identities emitted after a trusted Django test run."""
    if artifact is None or artifact.get("expected") != expected:
        return {"status": "fail", "detail": "missing trusted unittest result",
                "passed": 0, "total": 0, "failed": 0, "errors": 1}
    tests = artifact.get("tests")
    if not isinstance(tests, list) or not tests:
        return {"status": "test_error", "detail": "empty structured unittest result",
                "passed": 0, "total": 0, "failed": 0, "errors": 1}
    exit_code = artifact.get("exit_code")
    if type(exit_code) is not int:
        return {"status": "fail", "detail": "invalid unittest completion metadata",
                "passed": 0, "total": len(tests), "failed": 0, "errors": len(tests)}
    parsed = []
    allowed = {"passed", "failed", "error", "skipped", "incomplete"}
    for test in tests:
        if (
            not isinstance(test, dict) or set(test) != {"id", "status"}
            or not isinstance(test["id"], str) or not isinstance(test["status"], str)
            or test["status"] not in allowed
        ):
            parsed = []
            break
        parsed.append((test["id"], test["status"]))
    if not parsed:
        return {"status": "fail", "detail": "invalid structured unittest outcomes",
                "passed": 0, "total": len(tests), "failed": 0, "errors": len(tests)}
    if len({test_id for test_id, _ in parsed}) != len(parsed):
        return {"status": "fail", "detail": "duplicate unittest identities",
                "passed": 0, "total": len(parsed), "failed": 0, "errors": len(parsed)}

    def label_seen(label: str) -> bool:
        normalized = label.replace("/", ".").removesuffix(".py").strip(".")
        return any(test_id == normalized or test_id.startswith(normalized + ".") for test_id, _ in parsed)

    if not all(label_seen(label) for label in expected):
        return {"status": "fail", "detail": "unittest run did not match expected labels",
                "passed": 0, "total": len(parsed), "failed": 0, "errors": len(parsed)}
    failed = sum(status == "failed" for _, status in parsed)
    errors = sum(status in ("error", "incomplete") for _, status in parsed)
    passed = len(parsed) - failed - errors
    if exit_code == 0 and passed > 0 and failed == 0 and errors == 0:
        status = "pass"
    elif errors > 0 and passed == 0 and failed == 0:
        status = "test_error"
    else:
        status = "fail"
    return {
        "status": status, "passed": passed, "total": len(parsed),
        "failed": failed, "errors": errors,
        "stdout_tail": str(artifact.get("stdout_tail") or "")[-1500:],
        "stderr": str(artifact.get("stderr_tail") or "")[-2000:],
    }


def grade_repo(grader_dir: Path, work_dir: Path, timeout: int = 15, tests_subdir: str = "tests_hidden",
               venv_dir: Path | str | None = None, base_dir: Path | str | None = None):
    """Run hidden pytest suite against a multi-file Python repository in an isolated temp directory."""
    started = time.monotonic()
    grader_dir, work_dir = Path(grader_dir), Path(work_dir)
    hidden_src = grader_dir / tests_subdir
    if not hidden_src.is_dir():
        return _result("test_error", started, detail=f"missing {tests_subdir}", passed=0, total=0)
    if not work_dir.is_dir():
        return _result("test_error", started, detail="missing work_dir", passed=0, total=0)
    if base_dir:
        control_changes = _control_file_changes(base_dir, work_dir)
        if control_changes:
            return _result("fail", started, detail=f"modified Python test controls: {', '.join(control_changes)}",
                           passed=0, total=0)

    with tempfile.TemporaryDirectory(prefix="oca-repo-grade-") as tmp:
        tmp_p = Path(tmp)
        candidate = tmp_p / "candidate"
        expected_tree = tmp_p / "expected"
        _safe_copy_tree(work_dir, candidate)
        identity_source = grader_dir / "reference"
        if not identity_source.is_dir():
            identity_source = Path(base_dir) if base_dir else work_dir
        _safe_copy_tree(identity_source, expected_tree)
        for tree in (candidate, expected_tree):
            shutil.copytree(hidden_src, tree / "_oca_hidden_tests")
            (tree / "_oca_grader_pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        if os.name != "nt":
            os.chmod(tmp_p, 0o755)
            for r, _, fs in os.walk(tmp_p):
                os.chmod(r, 0o755)
                for fn in fs:
                    os.chmod(os.path.join(r, fn), 0o644)

        env = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        py_exe = sys.executable
        worker_venv = None
        if venv_dir:
            cand = Path(venv_dir) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if cand.is_file():
                py_exe = str(cand)
                worker_venv = venv_dir
                env["VIRTUAL_ENV"] = str(venv_dir)
        if os.name == "nt":
            for k in ("SYSTEMROOT", "TEMP", "TMP", "PATH"):
                if k in os.environ:
                    env[k] = os.environ[k]
        else:
            path_head = f"{Path(py_exe).parent}:" if venv_dir else ""
            env["PATH"] = f"{path_head}/usr/local/bin:/usr/bin:/bin"

        cmd = [py_exe, "-I", "-S", "-B", "-c", PYTEST_WORKER]

        def pytest_args(tree: Path, *, collect_only: bool) -> list[str]:
            args = [
                "-q", "--tb=short", "-c", str(tree / "_oca_grader_pytest.ini"),
                "--confcutdir", str(tree / "_oca_hidden_tests"), "--rootdir", str(tree),
                "-o", "cache_dir=/tmp/oca_pytest_cache_unused", "-p", "no:cacheprovider",
            ]
            if collect_only:
                args.append("--collect-only")
            args.append(str(tree / "_oca_hidden_tests"))
            return args

        try:
            collect_request, collect_nonce = _worker_request(
                [expected_tree / "src", expected_tree] if (expected_tree / "src").is_dir() else [expected_tree],
                venv_dir=worker_venv, args=pytest_args(expected_tree, collect_only=True), expected=[],
            )
            collect_proc = subprocess.run(
                cmd,
                input=collect_request,
                capture_output=True, timeout=timeout, cwd=expected_tree, env=env,
                preexec_fn=None if os.name == "nt" else _limits(timeout),
            )
            collected_artifact = _decode_worker_artifact(collect_proc, "pytest", collect_nonce)
            expected_nodeids = collected_artifact.get("collected") if collected_artifact else None
            if (
                not isinstance(expected_nodeids, list)
                or not expected_nodeids
                or not all(isinstance(nodeid, str) for nodeid in expected_nodeids)
                or len(expected_nodeids) != len(set(expected_nodeids))
                or collected_artifact.get("exit_code") != 0
                or collected_artifact.get("collection_errors")
            ):
                return _result("test_error", started, detail="trusted hidden-test collection failed",
                               passed=0, total=0)
            shutil.rmtree(expected_tree)
            test_request, test_nonce = _worker_request(
                [candidate / "src", candidate] if (candidate / "src").is_dir() else [candidate],
                venv_dir=worker_venv, args=pytest_args(candidate, collect_only=False),
                expected=expected_nodeids,
            )
            proc = subprocess.run(
                cmd,
                input=test_request,
                capture_output=True, timeout=timeout, cwd=candidate, env=env,
                preexec_fn=None if os.name == "nt" else _limits(timeout),
            )
        except subprocess.TimeoutExpired:
            return _result("test_timeout", started, passed=0, total=0)

    verdict = _pytest_artifact_verdict(
        _decode_worker_artifact(proc, "pytest", test_nonce), expected_nodeids, exact_nodeids=True,
    )
    return _result(started=started, **verdict)


_GRADER_INFRA_DETAILS = (
    "missing swe_spec.json",
    "test_patch failed:",
    "gold patch failed:",
    "missing tests_hidden",
    "missing work_dir",
    "no django test labels",
    "no pytest targets",
    "bare test names without test_files",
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
    if kind == "swe_verified":
        from .benchmarks.swe_verified import grade_swe_workspace, resolve_swe_task_protocol
        _, wall_t, cpu_t = resolve_swe_task_protocol(task, grade_cfg, fallback_timeout=timeout)
        if cpu_limit is not None:
            cpu_t = cpu_limit
        return grade_swe_workspace(task, work_dir, timeout=wall_t, cpu_limit=cpu_t, model_patch=model_patch)
    if kind == "repo_pytest":
        return grade_repo(
            task.grader_dir, work_dir, timeout=timeout, venv_dir=getattr(task, "venv_dir", None),
            base_dir=getattr(task, "task_dir", None),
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
                row[variant] = grade_repo(t.grader_dir, path, timeout)["status"]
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
