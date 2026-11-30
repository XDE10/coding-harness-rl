"""Candidate-side JSON call runner. Everything this process emits is untrusted."""

import contextlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    # Initialize the standard library before exposing the candidate's import paths.
    request = json.load(sys.stdin)
    sys.path[:0] = ["/submission/src", "/submission"]
    with contextlib.redirect_stdout(sys.stderr):
        try:
            if request["module"] == "oca_submission_adapter" and Path("/adapter.py").is_file():
                spec = importlib.util.spec_from_file_location("oca_submission_adapter", "/adapter.py")
                target = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(target)
            else:
                target = importlib.import_module(request["module"])
            for name in request["callable"].split("."):
                target = getattr(target, name)
            value = target(*request["args"], **request["kwargs"])
        except Exception as error:
            response = {"raises": type(error).__name__}
        else:
            response = {"value": value}
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
