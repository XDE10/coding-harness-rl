from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from oca._isolated_grading import (
    ISOLATED_GRADER_PROTOCOL, LEGACY_GRADING_ENV, IsolationUnavailable, make_submission, prepare_grading_config,
    _run_controller,
)
from oca.benchmarks.swe_verified import grade_swe_dir
from oca.grade import grade_repo


class IsolatedGradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.grader, self.work = root / "grader", root / "work"
        self.grader.mkdir()
        self.work.mkdir()
        (self.grader / "swe_spec.json").write_text(json.dumps({"fail_to_pass": ["test_legacy.py"]}))

    def test_legacy_suites_require_an_explicit_opt_in(self):
        hidden = self.grader / "tests_hidden"
        hidden.mkdir()
        (hidden / "test_legacy.py").write_text("def test_example(): assert True\n")
        (self.work / "test_legacy.py").write_text("def test_example(): assert True\n")
        with patch.dict(os.environ, {LEGACY_GRADING_ENV: "0"}):
            for grade in (grade_repo, grade_swe_dir):
                self.assertTrue(grade(self.grader, self.work)["grade_infra_error"])
        with patch.dict(os.environ, {LEGACY_GRADING_ENV: "1"}):
            completed = subprocess.CompletedProcess([], 0, b"1 passed in 0.01s\n", b"")
            for grade in (grade_repo, grade_swe_dir):
                with patch(f"{grade.__module__}._run_in_grader_sandbox", return_value=completed) as run:
                    self.assertEqual(grade(self.grader, self.work)["status"], "pass")
                    self.assertTrue(grade(self.grader, self.work, allow_legacy=False)["grade_infra_error"])
                    run.assert_called_once()

    def test_run_preflight_records_policy_and_rejects_unmigrated_tasks(self):
        task = SimpleNamespace(kind="swe_verified", grader_dir=self.grader, id="unmigrated-task")
        with patch.dict(os.environ, {LEGACY_GRADING_ENV: "0"}):
            with self.assertRaisesRegex(ValueError, "unmigrated-task"):
                prepare_grading_config({}, [task])
        (self.grader / "tests_isolated").mkdir()
        with patch.dict(os.environ, {LEGACY_GRADING_ENV: "0"}):
            cfg = prepare_grading_config({"grade": {"timeout_seconds": 5}}, [task])
        self.assertEqual(cfg["grade"], {"allow_legacy_grading": False, "timeout_seconds": 5,
                                       "isolated_protocol": ISOLATED_GRADER_PROTOCOL})

    def test_django_runner_requires_trusted_reproduction(self):
        (self.grader / "swe_spec.json").write_text(json.dumps({
            "runner": "django_runtests", "django_labels": ["example"],
        }))
        with patch("oca.benchmarks.swe_verified._run_in_grader_sandbox") as run:
            self.assertTrue(grade_swe_dir(self.grader, self.work, allow_legacy=False)["grade_infra_error"])
            run.assert_not_called()
            run.return_value = SimpleNamespace(returncode=0, stdout=b"Ran 2 tests in 0.01s\n\nOK\n", stderr=b"")
            verdict = grade_swe_dir(self.grader, self.work, allow_legacy=True)
            self.assertEqual((verdict["status"], verdict["passed"]), ("pass", 2))
            self.assertEqual(run.call_args.args[1][1:], ["tests/runtests.py", "--verbosity=1", "--parallel=1", "example"])

    def test_isolated_swe_uses_candidate_patch_without_copying_hidden_assets(self):
        isolated = self.grader / "tests_isolated"
        isolated.mkdir()
        (self.grader / "clean_tests").mkdir()
        (self.grader / "clean_tests" / "private_test.py").write_text("# trusted asset\n")
        (self.grader / "test_patch.diff").write_text("# legacy patch\n")
        (self.work / "solution.py").write_text("def answer():\n    return 2\n")
        model_patch = (
            "diff --git a/solution.py b/solution.py\n--- a/solution.py\n+++ b/solution.py\n"
            "@@ -1,2 +1,2 @@\n def answer():\n-    return 2\n+    return 3\n"
        )

        def trusted_grader(suite, candidate, timeout, **kwargs):
            self.assertEqual(suite, isolated)
            self.assertEqual(sorted(p.name for p in candidate.iterdir()), ["solution.py"])
            self.assertIn("return 3", (candidate / "solution.py").read_text())
            return {"status": "pass", "grading_protocol": ISOLATED_GRADER_PROTOCOL}

        for grade in (grade_repo, grade_swe_dir):
            with patch(f"{grade.__module__}.grade_isolated_suite", side_effect=trusted_grader):
                result = grade(self.grader, self.work, model_patch=model_patch, allow_legacy=True)
            self.assertEqual(result["status"], "pass")
        self.assertEqual(result["swe_grader_protocol"], ISOLATED_GRADER_PROTOCOL)
        self.assertIn("return 2", (self.work / "solution.py").read_text())

    def test_controller_keeps_skipped_cases_in_the_scoring_denominator(self):
        isolated = self.grader / "tests_isolated"
        isolated.mkdir()
        (isolated / "test_cases.py").write_text(
            "import pytest\n"
            "def test_value(submission):\n"
            "    assert submission.call('solution', 'value') == {'value': 2}\n"
            "@pytest.mark.skip(reason='unavailable fixture')\n"
            "def test_another_case():\n"
            "    pass\n", encoding="utf-8",
        )
        candidate = SimpleNamespace(call=lambda *_args: {"value": 2})
        with chdir(self.tmp.name), patch("oca._isolated_grading.make_submission", return_value=candidate), \
                patch.dict(os.environ, {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "--capture=sys"}):
            result = _run_controller(str(isolated), self.work, None, 5, 5)
        self.assertEqual((result["status"], result["passed"], result["total"], result["skipped"]),
                         ("fail", 1, 2, 1))

    def test_controller_rejects_mismatched_or_incomplete_reports(self):
        def fake_pytest(_args, *, plugins):
            recorder, = plugins
            item, other = (SimpleNamespace(nodeid=node) for node in ("test_cases.py::test_one", "test_cases.py::test_two"))
            for node in (item, other):
                recorder.pytest_itemcollected(node)
            recorder.pytest_collection_finish(SimpleNamespace(items=[item] if mode == "deselected" else [item, other]))
            recorder.call("solution", "value")
            for node in (item, other):
                for phase in ("setup", "call", "teardown"):
                    report = SimpleNamespace(nodeid=node.nodeid, when=phase, outcome="passed")
                    if node is other and (mode == "deselected" or mode == "missing_node"
                                          or mode == "missing_phase" and phase == "teardown"):
                        continue
                    recorder.pytest_runtest_logreport(report)
                    if node is other and phase == "call" and mode == "duplicate":
                        recorder.pytest_runtest_logreport(report)
            return 0

        candidate = SimpleNamespace(call=lambda *_args: {"value": 2})
        with chdir(self.tmp.name), patch("oca._isolated_grading.make_submission", return_value=candidate), \
                patch("pytest.main", side_effect=fake_pytest):
            for mode in ("deselected", "missing_node", "missing_phase", "duplicate"):
                with self.subTest(mode=mode):
                    result = _run_controller(str(self.grader), self.work, None, 5, 5)
                    self.assertTrue(result["grade_infra_error"])
                    self.assertIn("incomplete or inconsistent", result["detail"])

    def test_linux_boundary_and_trusted_pytest_verdicts(self):
        isolated = self.grader / "tests_isolated"
        isolated.mkdir()
        (self.work / "solution.py").write_text("def double(n):\n    return n * 2\n")
        try:
            candidate = make_submission(self.work, isolated, None, 10, 5)
        except IsolationUnavailable as error:
            if os.environ.get("OCA_REQUIRE_ISOLATED_GRADING_TEST") == "1":
                self.fail(str(error))
            self.skipTest(str(error))

        # The evaluation suite remains outside all filesystem mounts passed to bubblewrap.
        self.assertIn("--unshare-all", candidate.command)
        self.assertNotIn(str(self.grader), candidate.command)
        self.assertNotIn(str(isolated), candidate.command)
        (isolated / "test_cases.py").write_text(
            "import pytest\n"
            "@pytest.fixture\n"
            "def transform(submission):\n"
            "    return lambda value: submission.call('solution', 'double', value)\n"
            "@pytest.mark.parametrize('value,expected', [(2, 4), (4, 8)])\n"
            "def test_double(transform, value, expected):\n"
            "    assert transform(value) == {'value': expected}\n"
        )
        for grade in (grade_repo, grade_swe_dir):
            verdict = grade(self.grader, self.work, timeout=25)
            self.assertEqual((verdict["status"], verdict["passed"]), ("pass", 2), verdict)
        (self.work / "solution.py").write_text("def double(n):\n    return n + 2\n")
        result = grade_repo(self.grader, self.work, timeout=25)
        self.assertEqual((result["status"], result["passed"], result["total"]), ("fail", 1, 2))
        self.assertNotIn("stdout_tail", result)
