import pytest


@pytest.fixture
def lint(submission):
    def diagnostics(source, enabled_codes=None):
        return submission.call("oca_submission_adapter", "lint", source, enabled_codes)["value"]

    return diagnostics


def test_basic_unused_and_used_imports(lint):
    source = "import math\nfrom collections import deque as dq\nimport pathlib.Path\nx = dq([1, 2])\n"
    assert lint(source) == [[1, "L101", "Unused import 'math'"], [3, "L101", "Unused import 'pathlib'"]]


def test_enabled_codes_filtering(lint):
    assert [row[1] for row in lint("import os\ndef fn(a=[]):\n    return a\n", ["L102"])] == ["L102"]


def test_unshadowed_import_used_inside_nested_function(lint):
    source = "import json\ndef serialize(payload):\n    def inner():\n        return json.dumps(payload)\n    return inner()\n"
    assert lint(source) == []


def test_noqa_with_trailing_explanation_and_lowercase(lint):
    source = (
        "import os  # noqa: l101 -- imported for side-effects\n"
        "import sys  # noqa: L102, L101 # legacy reason\n"
        "import math  # noqa: L102 -- wrong code for unused import\n"
    )
    assert [row[:2] for row in lint(source)] == [[3, "L101"]]


def test_parse_suppressions_ignores_string_literals_and_normalizes(submission):
    source = 'msg = "# noqa: L101"\nimport re  # NOQA: l101 -- regex unused\n'
    queries = [[1, "L101"], [2, "L101"], [2, "l101"]]
    assert submission.call("oca_submission_adapter", "suppression_status", source, queries) == {
        "value": [False, True, True],
    }


@pytest.mark.parametrize(("source", "name"), [
    ("import json\ndef format_data(json):\n    return str(json)\n", "json"),
    ("from typing import Any\ndef compute():\n    Any = 42\n    return Any + 1\n", "Any"),
])
def test_shadowing_does_not_mark_outer_import_used(lint, source, name):
    diagnostics = lint(source)
    assert [row[:2] for row in diagnostics] == [[1, "L101"]]
    assert name in diagnostics[0][2]


def test_default_argument_evaluated_in_outer_scope_marks_import_used(lint):
    assert lint("import json\ndef parse(json=json.loads):\n    return json('{}')\n") == []
