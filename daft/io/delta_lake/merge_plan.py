"""Merge clause model and plan resolution for Delta Lake MERGE.

Resolves ``write_deltalake(mode="merge")`` kwargs (and optional ``merge_clauses``)
into an ordered ``MergePlan`` consumed by phase-1/2. SQL strings use
``source.`` / ``target.`` qualifiers (Spark / delta-rs style); they are rewritten
to prefixed column names for Daft ``sql_expr`` evaluation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from daft.sql import sql_expr

ClauseKind = Literal[
    "matched_update",
    "matched_delete",
    "not_matched_insert",
    "not_matched_by_source_update",
    "not_matched_by_source_delete",
]


@dataclass(frozen=True)
class MergeClause:
    """One ordered MERGE clause (Spark WHEN … THEN …).

    Attributes:
        kind: Clause category.
        condition: Optional SQL predicate with ``source.`` / ``target.`` qualifiers.
        updates: Column-to-SQL expression map for update clauses (``None`` = update all from source).
        inserts: Column-to-SQL expression map for insert, or ``"all"`` for insert-all.
    """

    kind: ClauseKind
    condition: str | None = None
    updates: Mapping[str, str] | None = None
    inserts: Mapping[str, str] | Literal["all"] | None = None


@dataclass(frozen=True)
class MergePlan:
    """Resolved merge configuration.

    Attributes:
        merge_keys: Equality join columns (same name on source and target).
        merge_predicate: Original ON SQL (informational; keys drive the join).
        clauses: Ordered clauses in evaluation order.
        allow_multiple_matches: Whether multiple source rows may match a target row.
        merge_schema: If True, allow adding source-only columns.
    """

    merge_keys: tuple[str, ...]
    merge_predicate: str | None
    merge_predicate_filter: str | None
    clauses: tuple[MergeClause, ...]
    allow_multiple_matches: bool = False
    merge_schema: bool = False
    target_pushdown_filter: str | None = None


_EXACT_EQ_PAIR = re.compile(
    r"^(?:target\.(?P<t>\w+)\s*=\s*source\.(?P<s>\w+)"
    r"|source\.(?P<s2>\w+)\s*=\s*target\.(?P<t2>\w+))$",
    re.IGNORECASE,
)


def _strip_outer_parens(expr: str) -> str:
    """Strip balanced outer parentheses around a SQL expression."""
    text = expr.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        in_quote = False
        wraps_all = True
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "'":
                if in_quote and i + 1 < len(text) and text[i + 1] == "'":
                    i += 2
                    continue
                in_quote = not in_quote
            elif not in_quote:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(text) - 1:
                        wraps_all = False
                        break
            i += 1
        if not wraps_all or depth != 0:
            break
        text = text[1:-1].strip()
    return text


def _split_top_level_keyword(sql: str, keyword: str) -> list[str]:
    """Split ``sql`` on top-level word ``keyword`` outside parens and single quotes."""
    parts: list[str] = []
    depth = 0
    in_quote = False
    start = 0
    kw_len = len(keyword)
    kw_lower = keyword.lower()
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            if in_quote and i + 1 < n and sql[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
            i += 1
            continue
        if not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Unbalanced parentheses in merge_predicate: {sql!r}")
            elif depth == 0 and sql[i : i + kw_len].lower() == kw_lower:
                before_ok = i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")
                after_ok = i + kw_len == n or not (sql[i + kw_len].isalnum() or sql[i + kw_len] == "_")
                if before_ok and after_ok:
                    parts.append(sql[start:i].strip())
                    i += kw_len
                    start = i
                    continue
        i += 1
    if in_quote:
        raise ValueError(f"Unterminated string literal in merge_predicate: {sql!r}")
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in merge_predicate: {sql!r}")
    parts.append(sql[start:].strip())
    return parts


def _collect_and_conjuncts(sql: str) -> list[str]:
    """Flatten nested top-level AND conjuncts and reject top-level OR."""
    stripped = _strip_outer_parens(sql)
    if not stripped:
        raise ValueError("merge_predicate contains an empty clause")
    or_parts = _split_top_level_keyword(stripped, "OR")
    if len(or_parts) > 1:
        raise ValueError(
            "merge_predicate with top-level OR is not supported; "
            "provide AND-connected `target.col = source.col` equalities"
        )
    and_parts = _split_top_level_keyword(stripped, "AND")
    if len(and_parts) == 1:
        return [stripped]
    out: list[str] = []
    for part in and_parts:
        out.extend(_collect_and_conjuncts(part))
    return out


def _has_qualifier_outside_quotes(sql: str, qualifier: str) -> bool:
    """Return True if ``qualifier.<ident>`` appears outside single-quoted literals."""
    pattern = re.compile(rf"\b{re.escape(qualifier)}\.(\w+)\b", re.IGNORECASE)
    in_quote = False
    buf: list[str] = []
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            if in_quote and i + 1 < len(sql) and sql[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
            buf.append(" ")
        elif not in_quote:
            buf.append(ch)
        else:
            buf.append(" ")
        i += 1
    return bool(pattern.search("".join(buf)))


def split_merge_predicate(predicate: str) -> tuple[list[str], str | None]:
    """Split Spark ``ON`` into merge keys and an optional extra AND filter.

    Args:
        predicate: SQL ON clause (``target.id = source.id [AND …]``).

    Returns:
        ``(merge_keys, extra_sql)`` where ``extra_sql`` applies to the full join.

    Raises:
        ValueError: Missing key equalities, renamed keys, or top-level OR.
    """
    if not predicate or not predicate.strip():
        raise ValueError("merge_predicate must be a non-empty SQL string")

    conjuncts = _collect_and_conjuncts(predicate)
    keys: list[str] = []
    seen: set[str] = set()
    extras: list[str] = []

    for clause in conjuncts:
        match = _EXACT_EQ_PAIR.match(clause)
        if match:
            t = match.group("t") or match.group("t2")
            s = match.group("s") or match.group("s2")
            assert t is not None and s is not None
            if t.lower() != s.lower():
                raise ValueError(
                    f"merge_predicate equality requires same column names on both sides; "
                    f"got target.{t} = source.{s}. Use merge_keys for renames (not yet supported)."
                )
            if t.lower() not in seen:
                seen.add(t.lower())
                keys.append(t)
        else:
            extras.append(clause)

    if not keys:
        raise ValueError(
            "merge_predicate must contain at least one top-level AND equality of the form "
            "`target.col = source.col` (same column name on both sides)"
        )
    extra_sql = " AND ".join(f"({e})" for e in extras) if extras else None
    return keys, extra_sql


def extract_target_pushdown_filter(predicate_filter: str | None) -> str | None:
    """Extract AND conjuncts referencing only ``target.*`` (stripped of ``target.``)."""
    if not predicate_filter:
        return None
    conjuncts = _collect_and_conjuncts(predicate_filter)
    target_only: list[str] = []
    for clause in conjuncts:
        if _has_qualifier_outside_quotes(clause, "target") and not _has_qualifier_outside_quotes(clause, "source"):
            stripped = _replace_qualifier_outside_quotes(clause, "target", "")
            target_only.append(f"({stripped})")
    return " AND ".join(target_only) if target_only else None


def parse_merge_predicate_keys(predicate: str) -> list[str]:
    """Parse equality ``ON`` predicate into same-named merge keys.

    Args:
        predicate: SQL like ``target.id = source.id AND target.sk = source.sk``.

    Returns:
        Ordered unique key column names (requires ``target.x = source.x`` same name).

    Raises:
        ValueError: If no pairs found, top-level OR is used, or sides use different names.
    """
    keys, _ = split_merge_predicate(predicate)
    return keys


def _replace_qualifier_outside_quotes(sql: str, qualifier: str, replacement_prefix: str) -> str:
    """Replace ``qualifier.<col>`` outside single-quoted string literals."""
    pattern = re.compile(rf"\b{re.escape(qualifier)}\.(\w+)\b", re.IGNORECASE)
    out: list[str] = []
    segment: list[str] = []
    in_quote = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            if not in_quote:
                out.append(pattern.sub(rf"{replacement_prefix}\1", "".join(segment)))
                segment.clear()
                in_quote = True
                out.append(ch)
            else:
                out.append(ch)
                if i + 1 < len(sql) and sql[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                in_quote = False
        elif in_quote:
            out.append(ch)
        else:
            segment.append(ch)
        i += 1
    if segment:
        out.append(pattern.sub(rf"{replacement_prefix}\1", "".join(segment)))
    return "".join(out)


def rewrite_merge_sql(sql: str) -> str:
    """Rewrite ``source.col`` / ``target.col`` to ``source_col`` / ``target_col``."""
    out = _replace_qualifier_outside_quotes(sql, "source", "source_")
    return _replace_qualifier_outside_quotes(out, "target", "target_")


def prefix_column(side: Literal["source", "target"], name: str) -> str:
    """Build a prefixed column name for the join frame."""
    return f"{side}_{name}"


_NONDETERMINISTIC_FUNC_RE = re.compile(
    r"\b("
    r"rand|random|random_int|random_double|uuid|uuid4|uuidv7|uuid_v7|"
    r"monotonically_increasing_id|"
    r"now|current_timestamp|current_date|current_time|"
    r"clock_timestamp|statement_timestamp|timeofday"
    r")\s*\(",
    flags=re.IGNORECASE,
)

_SOURCE_REF_RE = re.compile(r"\bsource\.([A-Za-z_][A-Za-z0-9_]*)\b", flags=re.IGNORECASE)


def _strip_sql_string_literals(sql: str) -> str:
    """Return ``sql`` with single- and double-quoted string literals blanked out."""
    out: list[str] = []
    in_quote: str | None = None
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if in_quote is not None:
            if ch == in_quote:
                if i + 1 < n and sql[i + 1] == in_quote:
                    i += 2
                    continue
                in_quote = None
            out.append(" ")
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _validate_deterministic_sql(sql: str | None, context: str) -> None:
    """Reject nondeterministic SQL functions in MERGE ON and WHEN conditions.

    Checks both the raw SQL text and the resolved Daft expression representation
    so registered function aliases (e.g. ``uuid_v7`` -> ``uuidv7``) and bare SQL
    keywords (e.g. ``CURRENT_DATE`` -> ``current_date()``) are rejected.
    """
    if not sql:
        return
    cleaned = _strip_sql_string_literals(sql)
    match = _NONDETERMINISTIC_FUNC_RE.search(cleaned)
    if match:
        raise ValueError(f"Nondeterministic expression {match.group(1)!r} is not allowed in MERGE {context}: {sql!r}")
    try:
        parsed_str = _strip_sql_string_literals(str(sql_expr(rewrite_merge_sql(sql))))
    except Exception:
        return
    match = _NONDETERMINISTIC_FUNC_RE.search(parsed_str)
    if match:
        raise ValueError(f"Nondeterministic expression {match.group(1)!r} is not allowed in MERGE {context}: {sql!r}")


def referenced_source_columns(
    plan: MergePlan,
    source_columns: Sequence[str],
    target_columns: Sequence[str],
) -> list[str]:
    """Return minimal ordered subset of ``source_columns`` referenced by ``plan``.

    Used to project the source DataFrame before materializing so unused columns
    (and any unused UDFs) are never evaluated.
    """
    src_by_lower = {c.lower(): c for c in source_columns}
    needed: list[str] = []
    seen: set[str] = set()

    def _add(col_name: str) -> None:
        resolved = src_by_lower.get(col_name.lower())
        if resolved is not None and resolved.lower() not in seen:
            seen.add(resolved.lower())
            needed.append(resolved)

    def _scan_sql(sql: str | None) -> None:
        if not sql:
            return
        for match in _SOURCE_REF_RE.finditer(_strip_sql_string_literals(sql)):
            _add(match.group(1))

    for key in plan.merge_keys:
        _add(key)
    _scan_sql(plan.merge_predicate_filter)

    for clause in plan.clauses:
        _scan_sql(clause.condition)
        if clause.kind == "matched_update":
            if clause.updates is None:
                for col_name in target_columns:
                    _add(col_name)
            else:
                for expr_sql in clause.updates.values():
                    _scan_sql(expr_sql)
        elif clause.kind == "not_matched_insert":
            if clause.inserts is None or (isinstance(clause.inserts, str) and clause.inserts.lower() == "all"):
                for col_name in target_columns:
                    _add(col_name)
            elif isinstance(clause.inserts, Mapping):
                for expr_sql in clause.inserts.values():
                    _scan_sql(expr_sql)
        elif clause.kind == "not_matched_by_source_update" and clause.updates is not None:
            for expr_sql in clause.updates.values():
                _scan_sql(expr_sql)

    return needed


def _matched_delete_only(clauses: Sequence[MergeClause]) -> bool:
    """Return True when multi-match is safe by default (no matched clauses, or single unconditional matched delete)."""
    matched = [c for c in clauses if c.kind.startswith("matched_")]
    if not matched:
        return True
    return len(matched) == 1 and matched[0].kind == "matched_delete" and matched[0].condition is None


def _validate_assignment_target_columns(
    clauses: Sequence[MergeClause],
    target_columns: Sequence[str],
) -> None:
    """Reject MERGE SET/INSERT maps that reference columns absent from the target."""
    target_lower = {c.lower() for c in target_columns}
    for clause in clauses:
        mapping: Mapping[str, str] | None = None
        if (
            clause.kind == "matched_update"
            and clause.updates is not None
            or clause.kind == "not_matched_by_source_update"
            and clause.updates is not None
        ):
            mapping = clause.updates
        elif clause.kind == "not_matched_insert" and isinstance(clause.inserts, Mapping):
            mapping = clause.inserts
        if mapping is None:
            continue
        for dest in mapping:
            if dest.lower() not in target_lower:
                raise ValueError(f"MERGE assignment column {dest!r} is not in the target schema")


def resolve_merge_plan(
    *,
    merge_keys: Sequence[str] | None = None,
    merge_predicate: str | None = None,
    when_matched: Literal["update", "delete"] | None = "update",
    when_not_matched: Literal["insert", "ignore"] | None = "insert",
    when_matched_update: Mapping[str, str] | Literal["all"] | None = None,
    when_matched_update_condition: str | None = None,
    when_matched_delete_condition: str | None = None,
    when_not_matched_insert: Mapping[str, str] | Literal["all"] | None = None,
    when_not_matched_insert_condition: str | None = None,
    merge_clauses: Sequence[MergeClause] | None = None,
    allow_multiple_matches: bool | None = None,
    merge_schema: bool = False,
) -> MergePlan:
    """Resolve shorthand kwargs or explicit ``merge_clauses`` into a ``MergePlan``.

    Args:
        merge_keys: Equality join columns.
        merge_predicate: SQL ON predicate; preferred when both are set.
        when_matched: Matched action shorthand (``update`` or ``delete``).
        when_not_matched: Unmatched source shorthand (``insert`` or ``ignore``).
        when_matched_update: Partial or full update map (implies matched update clause).
        when_matched_update_condition: Optional condition on the update clause.
        when_matched_delete_condition: If set (or ``when_matched="delete"``), add delete clause.
        when_not_matched_insert: Insert map or ``"all"``.
        when_not_matched_insert_condition: Optional insert condition.
        merge_clauses: Explicit ordered clauses (overrides shorthand when set).
        allow_multiple_matches: Multi-match policy; defaults to True when matched clauses are delete-only.
        merge_schema: Opt-in schema evolution flag.

    Returns:
        Resolved ``MergePlan``.
    """
    predicate_filter: str | None = None
    if merge_predicate:
        _validate_deterministic_sql(merge_predicate, "ON predicate")
        keys, predicate_filter = split_merge_predicate(merge_predicate)
    elif merge_keys:
        keys = list(merge_keys)
    else:
        raise ValueError("mode='merge' requires merge_keys or merge_predicate")

    if not keys:
        raise ValueError("merge_keys / merge_predicate must yield a non-empty key list")

    if merge_clauses is not None:
        clauses = tuple(merge_clauses)
    else:
        clauses = _clauses_from_shorthand(
            when_matched=when_matched,
            when_not_matched=when_not_matched,
            when_matched_update=when_matched_update,
            when_matched_update_condition=when_matched_update_condition,
            when_matched_delete_condition=when_matched_delete_condition,
            when_not_matched_insert=when_not_matched_insert,
            when_not_matched_insert_condition=when_not_matched_insert_condition,
        )

    for clause in clauses:
        _validate_deterministic_sql(clause.condition, f"{clause.kind} condition")

    matched_clauses = [c for c in clauses if c.kind.startswith("matched_")]
    if allow_multiple_matches is True and any(c.kind == "matched_update" for c in matched_clauses):
        raise ValueError("allow_multiple_matches=True is only supported when all WHEN MATCHED clauses are DELETE")
    if allow_multiple_matches is None:
        allow_multiple_matches = _matched_delete_only(clauses)

    target_pushdown = extract_target_pushdown_filter(predicate_filter)
    return MergePlan(
        merge_keys=tuple(keys),
        merge_predicate=merge_predicate,
        merge_predicate_filter=predicate_filter,
        clauses=clauses,
        allow_multiple_matches=bool(allow_multiple_matches),
        merge_schema=bool(merge_schema),
        target_pushdown_filter=target_pushdown,
    )


def _clauses_from_shorthand(
    *,
    when_matched: Literal["update", "delete"] | None,
    when_not_matched: Literal["insert", "ignore"] | None,
    when_matched_update: Mapping[str, str] | Literal["all"] | None,
    when_matched_update_condition: str | None,
    when_matched_delete_condition: str | None,
    when_not_matched_insert: Mapping[str, str] | Literal["all"] | None,
    when_not_matched_insert_condition: str | None,
) -> tuple[MergeClause, ...]:
    """Build ordered clauses from shorthand kwargs."""
    clauses: list[MergeClause] = []
    matched = (when_matched or "update").lower()

    if matched == "delete" and when_matched_update is None:
        clauses.append(MergeClause(kind="matched_delete", condition=when_matched_delete_condition))
    else:
        if when_matched_update is None or (
            isinstance(when_matched_update, str) and when_matched_update.lower() == "all"
        ):
            updates: Mapping[str, str] | None = None  # update-all from source
        elif isinstance(when_matched_update, Mapping):
            updates = dict(when_matched_update)
        else:
            updates = None
        clauses.append(
            MergeClause(
                kind="matched_update",
                condition=when_matched_update_condition,
                updates=updates,
            )
        )
        if when_matched_delete_condition is not None:
            clauses.append(MergeClause(kind="matched_delete", condition=when_matched_delete_condition))

    not_matched = (when_not_matched or "insert").lower()
    if not_matched != "ignore":
        if when_not_matched_insert is None or (
            isinstance(when_not_matched_insert, str) and when_not_matched_insert.lower() == "all"
        ):
            inserts: Mapping[str, str] | Literal["all"] = "all"
        else:
            inserts = dict(when_not_matched_insert)  # type: ignore[arg-type]
        clauses.append(
            MergeClause(
                kind="not_matched_insert",
                condition=when_not_matched_insert_condition,
                inserts=inserts,
            )
        )

    if not clauses:
        raise ValueError("merge produced no clauses; check when_matched / when_not_matched options")
    return tuple(clauses)


def MatchedUpdate(
    set: Mapping[str, str] | None = None,
    condition: str | None = None,
    *,
    updates: Mapping[str, str] | None = None,
) -> MergeClause:
    """Matched UPDATE clause (``set`` or ``updates`` maps column to SQL expr; None = all)."""
    mapping = set if set is not None else updates
    return MergeClause(kind="matched_update", condition=condition, updates=mapping)


def MatchedDelete(condition: str | None = None) -> MergeClause:
    """Matched DELETE clause."""
    return MergeClause(kind="matched_delete", condition=condition)


def NotMatchedInsertAll(condition: str | None = None) -> MergeClause:
    """NOT MATCHED INSERT *."""
    return MergeClause(kind="not_matched_insert", condition=condition, inserts="all")


def NotMatchedInsert(
    values: Mapping[str, str],
    condition: str | None = None,
) -> MergeClause:
    """NOT MATCHED INSERT with column map."""
    return MergeClause(kind="not_matched_insert", condition=condition, inserts=dict(values))


def NotMatchedBySourceUpdate(
    set: Mapping[str, str] | None = None,
    condition: str | None = None,
    *,
    updates: Mapping[str, str] | None = None,
) -> MergeClause:
    """NOT MATCHED BY SOURCE UPDATE."""
    mapping = set if set is not None else updates
    return MergeClause(kind="not_matched_by_source_update", condition=condition, updates=mapping)


def NotMatchedBySourceDelete(condition: str | None = None) -> MergeClause:
    """NOT MATCHED BY SOURCE DELETE."""
    return MergeClause(kind="not_matched_by_source_delete", condition=condition)


def merge_plan_to_dict(plan: MergePlan) -> dict[str, Any]:
    """Serialize plan for debugging / tests."""
    return {
        "merge_keys": list(plan.merge_keys),
        "merge_predicate": plan.merge_predicate,
        "merge_predicate_filter": plan.merge_predicate_filter,
        "allow_multiple_matches": plan.allow_multiple_matches,
        "merge_schema": plan.merge_schema,
        "clauses": [
            {
                "kind": c.kind,
                "condition": c.condition,
                "updates": dict(c.updates) if c.updates is not None else None,
                "inserts": (dict(c.inserts) if isinstance(c.inserts, Mapping) else c.inserts),
            }
            for c in plan.clauses
        ],
    }


__all__ = [
    "ClauseKind",
    "MatchedDelete",
    "MatchedUpdate",
    "MergeClause",
    "MergePlan",
    "NotMatchedBySourceDelete",
    "NotMatchedBySourceUpdate",
    "NotMatchedInsert",
    "NotMatchedInsertAll",
    "extract_target_pushdown_filter",
    "merge_plan_to_dict",
    "parse_merge_predicate_keys",
    "prefix_column",
    "referenced_source_columns",
    "resolve_merge_plan",
    "rewrite_merge_sql",
    "split_merge_predicate",
]
