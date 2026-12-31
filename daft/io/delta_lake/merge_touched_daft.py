"""Touched-file discovery for Delta Lake MERGE using Daft DataFrames.

Scans a pinned ``DeltaTable`` snapshot via ``DeltaLakeMergeDataSource``, joins
with the source DataFrame on the runner, and returns only per-file aggregates
to the driver.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from deltalake import DeltaTable

from daft import col, lit
from daft.functions import monotonically_increasing_id, when
from daft.io.delta_lake.merge_constants import (
    FILE_PATH_COLUMN,
    SOURCE_ROW_ID_COLUMN,
    TARGET_ROW_ID_COLUMN,
    assert_no_reserved_merge_columns,
)
from daft.io.delta_lake.merge_plan import (
    extract_target_pushdown_filter,
    prefix_column,
    rewrite_merge_sql,
)
from daft.io.delta_lake.merge_scan import DeltaLakeMergeDataSource
from daft.io.delta_lake.merge_table_guard import assert_table_supported_for_merge
from daft.io.delta_lake.merge_touched_files import (
    DeltaMergeMultipleMatchesError,
    TouchedFilesResult,
    list_delta_data_files,
)
from daft.sql import sql_expr

if TYPE_CHECKING:
    from daft.daft import IOConfig
    from daft.dataframe import DataFrame


def _columns_referenced(sql: str, side: str, available: Sequence[str]) -> list[str]:
    """Return columns from ``available`` referenced as ``<side>.<col>`` in ``sql``."""
    avail_by_lower = {c.lower(): c for c in available}
    found: list[str] = []
    for match in re.finditer(rf"\b{re.escape(side)}\.(\w+)\b", sql, flags=re.IGNORECASE):
        name = avail_by_lower.get(match.group(1).lower())
        if name is not None and name not in found:
            found.append(name)
    return found


def find_touched_files_daft(
    source: DataFrame,
    table: DeltaTable | str,
    merge_keys: Sequence[str],
    *,
    storage_options: dict[str, str] | None = None,
    io_config: IOConfig | None = None,
    allow_multiple_matches: bool = False,
    merge_predicate_filter: str | None = None,
    target_pushdown_filter: str | None = None,
    matched_conditions: Sequence[str | None] | None = None,
    nmbs_conditions: Sequence[str | None] | None = None,
    include_not_matched_by_source_files: bool = False,
    source_row_id_col: str | None = None,
    collect_matched_source_ids: bool = False,
    insert_only_matched: bool = False,
) -> TouchedFilesResult:
    """Find touched Delta data files via a Delta-aware Daft join.

    Args:
        source: Source DataFrame.
        table: Pinned target ``DeltaTable`` or URI.
        merge_keys: Equality join columns on both sides.
        storage_options: Optional delta-rs options when ``table`` is a URI.
        io_config: Optional Daft IO config for object-store reads.
        allow_multiple_matches: If True, skip multi-match error.
        merge_predicate_filter: Extra ``ON`` SQL applied to the join.
        target_pushdown_filter: Optional target-only SQL pushed onto target scan.
        matched_conditions: Optional sequence of ``WHEN MATCHED`` clause
            conditions (``None`` entry = unconditional). When provided, only
            files where at least one row satisfies a matched clause are marked
            touched, while duplicate-match validation still runs on all ``ON``
            matches.
        nmbs_conditions: Optional sequence of ``NOT MATCHED BY SOURCE`` clause
            conditions (``None`` entry = unconditional). Only files containing
            at least one qualifying unmatched target row are added.
        include_not_matched_by_source_files: Backward-compatible flag equivalent
            to an unconditional NMBS clause when ``nmbs_conditions`` is None.
        source_row_id_col: Optional column name on ``source`` holding a stable
            source row ID.
        collect_matched_source_ids: When True and ``source_row_id_col`` is
            present, keep a runner-side DataFrame of distinct matched source
            row IDs for insert anti-joins (insert-only plans or skipped matched
            files when conditional clauses miss every row in a file).
        insert_only_matched: When True, the plan has inserts but no WHEN MATCHED
            clauses; matched source IDs are required even though no files rewrite.

    Returns:
        ``TouchedFilesResult`` with distinct Delta-log relative paths to rewrite.

    Raises:
        ValueError: Missing keys or empty ``merge_keys``.
        DeltaMergeMultipleMatchesError: Multiple source rows match one target row.
    """
    if not merge_keys:
        raise ValueError("merge_keys must be a non-empty sequence")

    src_col_names = [c for c in source.column_names if c != SOURCE_ROW_ID_COLUMN]
    assert_no_reserved_merge_columns(src_col_names, side="source")
    for key in merge_keys:
        if key.lower() in {SOURCE_ROW_ID_COLUMN.lower(), TARGET_ROW_ID_COLUMN.lower(), FILE_PATH_COLUMN.lower()}:
            raise ValueError(f"merge key collides with reserved merge column: {key}")
        if key not in source.column_names:
            raise ValueError(f"source is missing merge key column(s): {[key]}")

    dt = table if isinstance(table, DeltaTable) else DeltaTable(table, storage_options=storage_options)
    assert_table_supported_for_merge(dt)
    read_version = dt.version()
    relative_paths = list_delta_data_files(dt)
    num_files = len(relative_paths)

    if num_files == 0:
        num_source = source.count_rows()
        return TouchedFilesResult(
            relative_paths=(),
            num_source_rows=num_source,
            num_matched_target_rows=0,
            num_target_files_scanned=0,
            read_version=read_version,
        )

    if target_pushdown_filter is None and merge_predicate_filter is not None:
        target_pushdown_filter = extract_target_pushdown_filter(merge_predicate_filter)

    effective_nmbs: list[str | None] = []
    if nmbs_conditions is not None:
        effective_nmbs = list(nmbs_conditions)
    elif include_not_matched_by_source_files:
        effective_nmbs = [None]

    pure_insert_only = insert_only_matched and not effective_nmbs
    target_full = DeltaLakeMergeDataSource(
        dt,
        io_config=io_config,
        include_file_path_column=not pure_insert_only,
    ).read()
    for key in merge_keys:
        if key not in target_full.column_names:
            raise ValueError(f"target is missing merge key column(s): {[key]}")

    target_scan = target_full
    if target_pushdown_filter and not effective_nmbs:
        target_scan = target_scan.where(sql_expr(target_pushdown_filter))

    # Minimal columns required for join, predicates, and clause conditions.
    needed_tgt = list(merge_keys)
    needed_src = list(merge_keys)
    extra_sqls: list[str] = []
    if merge_predicate_filter:
        extra_sqls.append(merge_predicate_filter)
    if matched_conditions is not None:
        for cond in matched_conditions:
            if cond:
                extra_sqls.append(cond)
    for cond in effective_nmbs:
        if cond:
            extra_sqls.append(cond)

    for sql in extra_sqls:
        for c in _columns_referenced(sql, "target", target_scan.column_names):
            if c not in needed_tgt:
                needed_tgt.append(c)
        for c in _columns_referenced(sql, "source", source.column_names):
            if c not in needed_src:
                needed_src.append(c)

    src_select = [col(c).alias(prefix_column("source", c)) for c in needed_src]
    has_src_rid = source_row_id_col is not None and source_row_id_col in source.column_names
    if has_src_rid:
        assert source_row_id_col is not None
        src_select.append(col(source_row_id_col))
    source_p = source.select(*src_select)

    left_on = [prefix_column("source", k) for k in merge_keys]
    right_on = [prefix_column("target", k) for k in merge_keys]

    # Insert-only fast path: no target rows can change, so skip file/row-ID
    # tracking and target-row aggregations (matches Spark InsertOnlyMergeExecutor).
    if pure_insert_only:
        insert_matched_src_ids: DataFrame | None = None
        if has_src_rid and collect_matched_source_ids:
            assert source_row_id_col is not None
            target_p_ins = target_scan.select(*[col(c).alias(prefix_column("target", c)) for c in needed_tgt])
            if merge_predicate_filter:
                matched_src = (
                    source_p.join(
                        target_p_ins,
                        left_on=left_on,  # type: ignore[arg-type]
                        right_on=right_on,  # type: ignore[arg-type]
                        how="inner",
                    )
                    .where(sql_expr(rewrite_merge_sql(merge_predicate_filter)))
                    .select(col(source_row_id_col).alias("_m_src_rid"))
                    .distinct()
                )
            else:
                matched_src = source_p.join(
                    target_p_ins,
                    left_on=left_on,  # type: ignore[arg-type]
                    right_on=right_on,  # type: ignore[arg-type]
                    how="semi",
                ).select(col(source_row_id_col).alias("_m_src_rid"))
            insert_matched_src_ids = matched_src.collect()

        return TouchedFilesResult(
            relative_paths=(),
            num_source_rows=source.count_rows(),
            num_matched_target_rows=0,
            num_target_files_scanned=num_files,
            read_version=read_version,
            matched_source_ids=insert_matched_src_ids,
        )

    target_with_id = target_scan.select(*needed_tgt, FILE_PATH_COLUMN).with_column(
        TARGET_ROW_ID_COLUMN, monotonically_increasing_id()
    )
    if effective_nmbs:
        target_with_id = target_with_id.collect()

    target_p = target_with_id.select(
        *[col(c).alias(prefix_column("target", c)) for c in needed_tgt],
        col(FILE_PATH_COLUMN),
        col(TARGET_ROW_ID_COLUMN),
    )

    joined = source_p.join(
        target_p,
        left_on=left_on,  # type: ignore[arg-type]
        right_on=right_on,  # type: ignore[arg-type]
        how="inner",
    )
    if merge_predicate_filter:
        joined = joined.where(sql_expr(rewrite_merge_sql(merge_predicate_filter)))

    # Determine whether each matched pair actually triggers any WHEN MATCHED clause.
    if matched_conditions is None or any(c is None for c in matched_conditions):
        hit_expr = lit(1)
    elif len(matched_conditions) == 0:
        hit_expr = lit(0)
    else:
        any_hit = lit(False)
        for cond in matched_conditions:
            assert cond is not None
            any_hit = any_hit | sql_expr(rewrite_merge_sql(cond)).fill_null(False)
        hit_expr = when(any_hit, lit(1)).otherwise(lit(0))

    # Narrow projection for aggregation / reuse (never materialize full join width).
    narrow_cols = [col(TARGET_ROW_ID_COLUMN), col(FILE_PATH_COLUMN), hit_expr.alias("_clause_hit")]
    if has_src_rid:
        assert source_row_id_col is not None
        narrow_cols.append(col(source_row_id_col))
    joined_narrow = joined.select(*narrow_cols)

    conditional_matched = matched_conditions is not None and any(c is not None for c in matched_conditions)
    needs_matched_source_ids = (
        has_src_rid and collect_matched_source_ids and (insert_only_matched or conditional_matched)
    )
    needs_reuse = bool(effective_nmbs) or needs_matched_source_ids
    if needs_reuse:
        joined_narrow = joined_narrow.collect()

    per_target_row = joined_narrow.groupby(TARGET_ROW_ID_COLUMN).agg(
        col(TARGET_ROW_ID_COLUMN).count().alias("_match_count"),
        col(FILE_PATH_COLUMN).min().alias(FILE_PATH_COLUMN),
        col("_clause_hit").max().alias("_row_hit"),
    )
    per_file = per_target_row.groupby(FILE_PATH_COLUMN).agg(
        col("_match_count").max().alias("_max_matches"),
        col(TARGET_ROW_ID_COLUMN).count().alias("_matched_rows"),
        col("_row_hit").sum().alias("_hit_rows"),
    )
    file_summary = per_file.to_pydict()
    touched_files = file_summary.get(FILE_PATH_COLUMN, [])
    max_matches = file_summary.get("_max_matches", [])
    matched_counts = file_summary.get("_matched_rows", [])
    hit_counts = file_summary.get("_hit_rows", [])

    if not allow_multiple_matches and any(m is not None and m > 1 for m in max_matches):
        raise DeltaMergeMultipleMatchesError(
            "MERGE matched multiple source rows to the same target row; "
            "this is only allowed for unconditional delete-only merges."
        )

    touched_rel: set[str] = {p for p, h in zip(touched_files, hit_counts) if p is not None and h is not None and h > 0}
    skipped_matched_files = any(h is None or h == 0 for h in hit_counts)
    matched_target_rows = int(sum(c for c in matched_counts if c is not None))

    if effective_nmbs:
        matched_ids = joined_narrow.select(col(TARGET_ROW_ID_COLUMN).alias("_matched_rid")).distinct()
        unmatched_target = target_p.join(
            matched_ids,
            left_on=[TARGET_ROW_ID_COLUMN],
            right_on=["_matched_rid"],
            how="anti",
        )
        if not any(cond is None for cond in effective_nmbs):
            qualifies = lit(False)
            for cond in effective_nmbs:
                assert cond is not None
                qualifies = qualifies | sql_expr(rewrite_merge_sql(cond)).fill_null(False)
            unmatched_target = unmatched_target.where(qualifies)

        nmbs_paths = unmatched_target.select(FILE_PATH_COLUMN).distinct().to_pydict().get(FILE_PATH_COLUMN, [])
        for path in nmbs_paths:
            if path is not None:
                touched_rel.add(path)

    matched_source_ids_df: DataFrame | None = None
    if needs_matched_source_ids and (insert_only_matched or skipped_matched_files):
        assert source_row_id_col is not None
        matched_source_ids_df = joined_narrow.select(col(source_row_id_col).alias("_m_src_rid")).distinct().collect()

    num_source = source.count_rows()

    return TouchedFilesResult(
        relative_paths=tuple(sorted(touched_rel)),
        num_source_rows=num_source,
        num_matched_target_rows=matched_target_rows,
        num_target_files_scanned=num_files,
        read_version=read_version,
        matched_source_ids=matched_source_ids_df,
    )


__all__ = ["find_touched_files_daft"]
