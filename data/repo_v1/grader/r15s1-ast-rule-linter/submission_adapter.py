"""Public operations for reading linter diagnostics and suppression decisions."""

from pylintlet import LinterEngine, parse_suppressions


def lint(source, enabled_codes=None):
    options = {} if enabled_codes is None else {"enabled_codes": set(enabled_codes)}
    return [[diag.line, diag.code, diag.message] for diag in LinterEngine(**options).lint_source(source)]


def suppression_status(source, queries):
    suppressions = parse_suppressions(source)
    return [suppressions.is_suppressed(line, code) for line, code in queries]
