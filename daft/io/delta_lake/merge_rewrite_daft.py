"""Rewrite touched Delta data files using Daft expressions and Delta writer.

Applies an ordered ``MergePlan`` over a pinned ``DeltaTable`` snapshot:

* Reads only touched target files via ``DeltaLakeMergeDataSource``.
* Derives ``matched``, ``unmatched_target``, and ``unmatched_source`` from the
  same full-predicate join.
* Assigns each row its first applicable clause in a single expression pass with
  SQL 3-valued logic (``NULL`` is treated as ``False``).
* Detects silent cast overflows/failures, validates recursive Delta nullability,
  preserves remove-only commits, and writes new Parquet files via Daft's
  ``write_deltalake`` builder.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

from deltalake import DeltaTable

from daft import col, element, lit
from daft.context import get_context
from daft.dataframe import DataFrame
from daft.datatype import DataType
from daft.expressions import Expression
from daft.functions import explode, list_count, list_flatten, list_map, monotonically_increasing_id, when
from daft.io.delta_lake._deltalake import delta_schema_to_pyarrow
from daft.io.delta_lake.merge_commit import require_remove_action_support
from daft.io.delta_lake.merge_constants import (
    ACTION_TAG_COLUMN,
    CLAUSE_INDEX_COLUMN,
    SOURCE_ROW_ID_COLUMN,
    TARGET_ROW_ID_COLUMN,
    assert_no_reserved_merge_columns,
)
from daft.io.delta_lake.merge_plan import (
    MergeClause,
    MergePlan,
    prefix_column,
    referenced_source_columns,
    resolve_merge_plan,
    rewrite_merge_sql,
)
from daft.io.delta_lake.merge_rewrite import RewriteResult
from daft.io.delta_lake.merge_scan import DeltaLakeMergeDataSource
from daft.io.delta_lake.merge_table_guard import assert_remove_paths_roundtrip, assert_table_supported_for_merge
from daft.io.delta_lake.merge_touched_files import DeltaMergeMultipleMatchesError, TouchedFilesResult
from daft.schema import Schema
from daft.sql import sql_expr

if TYPE_CHECKING:
    from daft.daft import IOConfig

_CAST_ERR_COL = "_daft_merge_cast_err"


def _target_schema_and_dtypes(
    dt: DeltaTable,
) -> tuple[list[str], dict[str, DataType]]:
    """Return ``(column_names, dtypes_by_name)`` from the target Delta schema."""
    pa_schema = delta_schema_to_pyarrow(dt.schema())
    daft_schema = Schema.from_pyarrow_schema(pa_schema)
    cols = [field.name for field in daft_schema]
    dtypes = {field.name: field.dtype for field in daft_schema}
    return cols, dtypes


def _validate_all_clause_source_columns(
    plan: MergePlan,
    source_columns: Sequence[str],
    target_columns: Sequence[str],
) -> None:
    """Reject UPDATE ALL / INSERT ALL when source is missing any target column."""
    src_lower = {c.lower() for c in source_columns}
    missing = [c for c in target_columns if c.lower() not in src_lower]
    if not missing:
        return
    for clause in plan.clauses:
        if clause.kind == "matched_update" and clause.updates is None:
            raise ValueError(
                f"WHEN MATCHED UPDATE ALL requires source to contain all target columns; missing: {missing}"
            )
        if clause.kind == "not_matched_insert" and (
            clause.inserts is None or (isinstance(clause.inserts, str) and clause.inserts.lower() == "all")
        ):
            raise ValueError(
                f"WHEN NOT MATCHED INSERT ALL requires source to contain all target columns; missing: {missing}"
            )


def _assign_clause_index(df: DataFrame, clauses: Sequence[MergeClause]) -> DataFrame:
    """Attach ``CLAUSE_INDEX_COLUMN`` = first matching clause index, or ``-1``.

    Evaluates conditions with SQL 3-valued logic: ``NULL`` / ``UNKNOWN`` is
    treated as ``False`` (clause miss) via ``fill_null(False)``.
    """
    expr: Expression = lit(-1)
    for idx in range(len(clauses) - 1, -1, -1):
        clause = clauses[idx]
        if clause.condition:
            cond = sql_expr(rewrite_merge_sql(clause.condition)).fill_null(False)
            expr = when(cond, lit(idx)).otherwise(expr)
        else:
            expr = lit(idx)
    return df.with_column(CLAUSE_INDEX_COLUMN, expr)


def _project_matched_delete_only_dedup(
    matched: DataFrame,
    target_p: DataFrame,
    clauses: Sequence[MergeClause],
    cols: Sequence[str],
    dtypes: Mapping[str, DataType],
) -> DataFrame:
    """Deduplicate multi-match delete-only rows per target row ID."""
    tagged = _assign_clause_index(matched, clauses)
    deleted_tids = (
        tagged.where(col(CLAUSE_INDEX_COLUMN) >= lit(0)).select(col(TARGET_ROW_ID_COLUMN).alias("_del_tid")).distinct()
    )
    matched_tids = matched.select(col(TARGET_ROW_ID_COLUMN).alias("_m_tid")).distinct()
    matched_targets = target_p.join(
        matched_tids,
        left_on=[TARGET_ROW_ID_COLUMN],
        right_on=["_m_tid"],
        how="inner",
    )
    base_proj = [col(prefix_column("target", c)).cast(dtypes[c]).alias(c) for c in cols]
    deleted_rows = matched_targets.join(
        deleted_tids,
        left_on=[TARGET_ROW_ID_COLUMN],
        right_on=["_del_tid"],
        how="inner",
    ).select(*base_proj, lit("delete").alias(ACTION_TAG_COLUMN), lit(False).alias(_CAST_ERR_COL))
    copied_rows = matched_targets.join(
        deleted_tids,
        left_on=[TARGET_ROW_ID_COLUMN],
        right_on=["_del_tid"],
        how="anti",
    ).select(*base_proj, lit("copy").alias(ACTION_TAG_COLUMN), lit(False).alias(_CAST_ERR_COL))
    return deleted_rows.concat(copied_rows)


def _project_matched_single_pass(
    matched: DataFrame,
    clauses: Sequence[MergeClause],
    cols: Sequence[str],
    dtypes: Mapping[str, DataType],
) -> DataFrame:
    """Classify and project matched rows in one expression pass."""
    tagged = _assign_clause_index(matched, clauses)
    idx_col = col(CLAUSE_INDEX_COLUMN)

    # Bind SQL assignment expressions once so volatile expressions evaluate identically for cast checks and writes.
    bound_exprs: dict[str, Expression] = {}
    bound_names: dict[tuple[int, str], str] = {}
    for idx, clause in enumerate(clauses):
        if clause.kind != "matched_update" or clause.updates is None:
            continue
        update_keys_lower = {k.lower(): k for k in clause.updates}
        for c_idx, c in enumerate(cols):
            if c.lower() in update_keys_lower:
                orig = update_keys_lower[c.lower()]
                bname = f"_daft_merge_m_{idx}_{c_idx}"
                raw_expr = sql_expr(rewrite_merge_sql(clause.updates[orig]))
                bound_exprs[bname] = when(idx_col == lit(idx), raw_expr).otherwise(lit(None))
                bound_names[(idx, c)] = bname
    if bound_exprs:
        tagged = tagged.with_columns(bound_exprs)

    action_expr: Expression = lit("copy")
    for idx in range(len(clauses) - 1, -1, -1):
        tag = "delete" if clauses[idx].kind == "matched_delete" else "update"
        action_expr = when(idx_col == lit(idx), lit(tag)).otherwise(action_expr)

    col_exprs: list[Expression] = []
    cast_err_expr: Expression = lit(False)
    for c in cols:
        dtype = dtypes[c]
        expr: Expression = col(prefix_column("target", c)).cast(dtype)
        col_cast_err: Expression = lit(False)
        for idx in range(len(clauses) - 1, -1, -1):
            clause = clauses[idx]
            if clause.kind != "matched_update":
                continue
            if clause.updates is None:
                raw_val = col(prefix_column("source", c))
                cast_val, err = _cast_value_with_error(tagged, raw_val, dtype)
            elif (idx, c) in bound_names:
                cast_val, err = _cast_value_with_error(tagged, col(bound_names[(idx, c)]), dtype)
            else:
                cast_val = col(prefix_column("target", c)).cast(dtype)
                err = lit(False)
            expr = when(idx_col == lit(idx), cast_val).otherwise(expr)
            col_cast_err = when(idx_col == lit(idx), err).otherwise(col_cast_err)
        col_exprs.append(expr.alias(c))
        cast_err_expr = cast_err_expr | col_cast_err.fill_null(False)

    return tagged.select(*col_exprs, action_expr.alias(ACTION_TAG_COLUMN), cast_err_expr.alias(_CAST_ERR_COL))


def _project_nmbs_single_pass(
    unmatched_target: DataFrame,
    clauses: Sequence[MergeClause],
    cols: Sequence[str],
    dtypes: Mapping[str, DataType],
) -> DataFrame:
    """Classify and project unmatched target rows (NOT MATCHED BY SOURCE)."""
    if not clauses:
        return unmatched_target.select(
            *[col(prefix_column("target", c)).cast(dtypes[c]).alias(c) for c in cols],
            lit("copy").alias(ACTION_TAG_COLUMN),
            lit(False).alias(_CAST_ERR_COL),
        )

    frame = unmatched_target
    for c in cols:
        sc = prefix_column("source", c)
        if sc not in frame.column_names:
            frame = frame.with_column(sc, lit(None).cast(dtypes[c]))

    tagged = _assign_clause_index(frame, clauses)
    idx_col = col(CLAUSE_INDEX_COLUMN)

    bound_exprs: dict[str, Expression] = {}
    bound_names: dict[tuple[int, str], str] = {}
    for idx, clause in enumerate(clauses):
        if clause.kind != "not_matched_by_source_update" or clause.updates is None:
            continue
        update_keys_lower = {k.lower(): k for k in clause.updates}
        for c_idx, c in enumerate(cols):
            if c.lower() in update_keys_lower:
                orig = update_keys_lower[c.lower()]
                bname = f"_daft_merge_nmbs_{idx}_{c_idx}"
                raw_expr = sql_expr(rewrite_merge_sql(clause.updates[orig]))
                bound_exprs[bname] = when(idx_col == lit(idx), raw_expr).otherwise(lit(None))
                bound_names[(idx, c)] = bname
    if bound_exprs:
        tagged = tagged.with_columns(bound_exprs)

    action_expr: Expression = lit("copy")
    for idx in range(len(clauses) - 1, -1, -1):
        tag = "delete" if clauses[idx].kind == "not_matched_by_source_delete" else "update"
        action_expr = when(idx_col == lit(idx), lit(tag)).otherwise(action_expr)

    col_exprs: list[Expression] = []
    cast_err_expr: Expression = lit(False)
    for c in cols:
        dtype = dtypes[c]
        expr: Expression = col(prefix_column("target", c)).cast(dtype)
        col_cast_err: Expression = lit(False)
        for idx in range(len(clauses) - 1, -1, -1):
            if (idx, c) not in bound_names:
                continue
            cast_val, err = _cast_value_with_error(tagged, col(bound_names[(idx, c)]), dtype)
            expr = when(idx_col == lit(idx), cast_val).otherwise(expr)
            col_cast_err = when(idx_col == lit(idx), err).otherwise(col_cast_err)
        col_exprs.append(expr.alias(c))
        cast_err_expr = cast_err_expr | col_cast_err.fill_null(False)

    return tagged.select(*col_exprs, action_expr.alias(ACTION_TAG_COLUMN), cast_err_expr.alias(_CAST_ERR_COL))


def _project_inserts_single_pass(
    unmatched_source: DataFrame,
    clauses: Sequence[MergeClause],
    cols: Sequence[str],
    dtypes: Mapping[str, DataType],
) -> DataFrame | None:
    """Classify and project unmatched source rows (NOT MATCHED INSERT)."""
    if not clauses:
        return None

    frame = unmatched_source
    for c in cols:
        tc = prefix_column("target", c)
        if tc not in frame.column_names:
            frame = frame.with_column(tc, lit(None).cast(dtypes[c]))

    tagged = _assign_clause_index(frame, clauses).where(col(CLAUSE_INDEX_COLUMN) >= lit(0))
    idx_col = col(CLAUSE_INDEX_COLUMN)

    bound_exprs: dict[str, Expression] = {}
    bound_names: dict[tuple[int, str], str] = {}
    for idx, clause in enumerate(clauses):
        if clause.inserts is None or (isinstance(clause.inserts, str) and clause.inserts.lower() == "all"):
            continue
        assert isinstance(clause.inserts, Mapping)
        insert_keys_lower = {k.lower(): k for k in clause.inserts}
        for c_idx, c in enumerate(cols):
            if c.lower() in insert_keys_lower:
                orig = insert_keys_lower[c.lower()]
                bname = f"_daft_merge_ins_{idx}_{c_idx}"
                raw_expr = sql_expr(rewrite_merge_sql(clause.inserts[orig]))
                bound_exprs[bname] = when(idx_col == lit(idx), raw_expr).otherwise(lit(None))
                bound_names[(idx, c)] = bname
    if bound_exprs:
        tagged = tagged.with_columns(bound_exprs)

    col_exprs: list[Expression] = []
    cast_err_expr: Expression = lit(False)
    for c in cols:
        dtype = dtypes[c]
        expr: Expression = lit(None).cast(dtype)
        col_cast_err: Expression = lit(False)
        for idx in range(len(clauses) - 1, -1, -1):
            clause = clauses[idx]
            if clause.inserts is None or (isinstance(clause.inserts, str) and clause.inserts.lower() == "all"):
                raw_val = col(prefix_column("source", c))
                cast_val, err = _cast_value_with_error(tagged, raw_val, dtype)
            elif (idx, c) in bound_names:
                cast_val, err = _cast_value_with_error(tagged, col(bound_names[(idx, c)]), dtype)
            else:
                cast_val = lit(None).cast(dtype)
                err = lit(False)
            expr = when(idx_col == lit(idx), cast_val).otherwise(expr)
            col_cast_err = when(idx_col == lit(idx), err).otherwise(col_cast_err)
        col_exprs.append(expr.alias(c))
        cast_err_expr = cast_err_expr | col_cast_err.fill_null(False)

    return tagged.select(*col_exprs, lit("insert").alias(ACTION_TAG_COLUMN), cast_err_expr.alias(_CAST_ERR_COL))


def _resolve_expr_dtype(frame: DataFrame, expr: Expression) -> DataType:
    """Resolve the Daft ``DataType`` of ``expr`` against ``frame`` without executing."""
    return frame.select(expr.alias("_v")).schema()["_v"].dtype


def _as_variable_list(expr: Expression, dtype: DataType) -> Expression:
    """Cast a FixedSizeList expression to variable-length List for list ops."""
    if dtype.is_fixed_size_list():
        return expr.cast(DataType.list(dtype.dtype))
    return expr


def _recursive_cast_error(
    raw_expr: Expression,
    cast_expr: Expression,
    raw_dtype: DataType,
    target_dtype: DataType,
    *,
    in_list: bool = False,
) -> Expression:
    """Build a boolean expression flagging silent non-null -> NULL cast failures recursively."""
    if raw_dtype == DataType.null() or raw_dtype == target_dtype:
        return lit(False)

    if not in_list:
        err: Expression = raw_expr.not_null() & cast_expr.is_null()
        if target_dtype.is_struct() and raw_dtype.is_struct():
            raw_fields = raw_dtype.fields
            for fname, tgt_ft in target_dtype.fields.items():
                if fname in raw_fields:
                    sub_err = _recursive_cast_error(
                        raw_expr[fname],
                        cast_expr[fname],
                        raw_fields[fname],
                        tgt_ft,
                        in_list=False,
                    )
                    err = err | (raw_expr.not_null() & sub_err)
        elif (target_dtype.is_list() or target_dtype.is_fixed_size_list()) and (
            raw_dtype.is_list() or raw_dtype.is_fixed_size_list()
        ):
            r_list = _as_variable_list(raw_expr, raw_dtype)
            c_list = _as_variable_list(cast_expr, target_dtype)
            sub_err = _recursive_cast_error(r_list, c_list, raw_dtype.dtype, target_dtype.dtype, in_list=True)
            err = err | (raw_expr.not_null() & sub_err)
        elif target_dtype.is_map() and raw_dtype.is_map():
            raw_entry_dt = DataType.struct({"key": raw_dtype.key_type, "value": raw_dtype.value_type})
            tgt_entry_dt = DataType.struct({"key": target_dtype.key_type, "value": target_dtype.value_type})
            r_entries = raw_expr.cast(DataType.list(raw_entry_dt))
            c_entries = cast_expr.cast(DataType.list(tgt_entry_dt))
            sub_err = _recursive_cast_error(r_entries, c_entries, raw_entry_dt, tgt_entry_dt, in_list=True)
            err = err | (raw_expr.not_null() & sub_err)
        return err

    # Inside a list: raw_expr is List[raw_dtype], cast_expr is List[target_dtype].
    err = list_count(raw_expr, "valid") != list_count(cast_expr, "valid")
    if target_dtype.is_struct() and raw_dtype.is_struct():
        raw_fields = raw_dtype.fields
        for fname, tgt_ft in target_dtype.fields.items():
            if fname in raw_fields and raw_fields[fname] != tgt_ft:
                r_field = list_map(raw_expr, element()[fname])
                c_field = list_map(cast_expr, element()[fname])
                err = err | _recursive_cast_error(r_field, c_field, raw_fields[fname], tgt_ft, in_list=True)
    elif (target_dtype.is_list() or target_dtype.is_fixed_size_list()) and (
        raw_dtype.is_list() or raw_dtype.is_fixed_size_list()
    ):
        r_in = (
            raw_expr.cast(DataType.list(DataType.list(raw_dtype.dtype))) if raw_dtype.is_fixed_size_list() else raw_expr
        )
        c_in = (
            cast_expr.cast(DataType.list(DataType.list(target_dtype.dtype)))
            if target_dtype.is_fixed_size_list()
            else cast_expr
        )
        err = err | _recursive_cast_error(
            list_flatten(r_in),
            list_flatten(c_in),
            raw_dtype.dtype,
            target_dtype.dtype,
            in_list=True,
        )
    elif target_dtype.is_map() and raw_dtype.is_map():
        raw_entry_dt = DataType.struct({"key": raw_dtype.key_type, "value": raw_dtype.value_type})
        tgt_entry_dt = DataType.struct({"key": target_dtype.key_type, "value": target_dtype.value_type})
        r_flat = list_flatten(raw_expr.cast(DataType.list(DataType.list(raw_entry_dt))))
        c_flat = list_flatten(cast_expr.cast(DataType.list(DataType.list(tgt_entry_dt))))
        err = err | _recursive_cast_error(r_flat, c_flat, raw_entry_dt, tgt_entry_dt, in_list=True)
    return err


def _cast_value_with_error(
    frame: DataFrame,
    raw_val: Expression,
    dtype: DataType,
) -> tuple[Expression, Expression]:
    """Return ``(cast_value, overflow_or_failure_flag)`` using resolved expression types."""
    raw_dtype = _resolve_expr_dtype(frame, raw_val)
    if raw_dtype == dtype:
        return raw_val, lit(False)
    cast_val = raw_val.cast(dtype)
    if raw_dtype == DataType.null():
        return cast_val, lit(False)
    err = _recursive_cast_error(raw_val, cast_val, raw_dtype, dtype, in_list=False)
    return cast_val, err


def _delta_type_to_daft(delta_type: object) -> DataType:
    """Convert a deltalake type object into a Daft ``DataType``."""
    import pyarrow as pa

    raw = delta_type.to_arrow()  # type: ignore[attr-defined]
    if isinstance(raw, pa.DataType):
        return DataType.from_arrow_type(raw)
    pa_type = pa.DataType._import_from_c_capsule(raw.__arrow_c_schema__())
    return DataType.from_arrow_type(pa_type)


def _check_nested_nullability(
    df: DataFrame,
    expr: Expression,
    delta_type: object,
    *,
    nullable: bool,
    path: str,
    parent_guard: Expression | None = None,
) -> None:
    """Recursively validate Delta ``NOT NULL`` constraints across nested types."""
    if not nullable:
        violation = expr.is_null() if parent_guard is None else (parent_guard & expr.is_null())
        bad_count = df.where(violation).count_rows()
        if bad_count > 0:
            raise ValueError(f"MERGE produced {bad_count} NULL value(s) for non-nullable Delta field {path!r}")

    child_guard = expr.not_null() if parent_guard is None else (parent_guard & expr.not_null())

    if hasattr(delta_type, "fields"):
        for sub in delta_type.fields:
            _check_nested_nullability(
                df,
                expr[sub.name],
                sub.type,
                nullable=sub.nullable,
                path=f"{path}.{sub.name}",
                parent_guard=child_guard,
            )
    elif hasattr(delta_type, "element_type"):
        element_contains_null = bool(getattr(delta_type, "contains_null", True))
        if not element_contains_null:
            arr_violation = child_guard & (list_count(expr, "null") > lit(0))
            bad_count = df.where(arr_violation).count_rows()
            if bad_count > 0:
                raise ValueError(
                    f"MERGE produced {bad_count} row(s) with NULL elements for non-nullable Delta array {path!r}"
                )
        elem_type = delta_type.element_type
        if hasattr(elem_type, "fields") or hasattr(elem_type, "element_type") or hasattr(elem_type, "value_type"):
            non_empty = child_guard & (list_count(expr, "all") > lit(0))
            exploded = df.where(non_empty).select(explode(expr).alias("_elem"))
            _check_nested_nullability(
                exploded,
                col("_elem"),
                elem_type,
                nullable=element_contains_null,
                path=f"{path}[]",
                parent_guard=None,
            )
    elif hasattr(delta_type, "key_type") and hasattr(delta_type, "value_type"):
        key_dt = _delta_type_to_daft(delta_type.key_type)
        val_dt = _delta_type_to_daft(delta_type.value_type)
        entry_list_dt = DataType.list(DataType.struct({"key": key_dt, "value": val_dt}))
        entry_list = expr.cast(entry_list_dt)
        non_empty_map = child_guard & (list_count(entry_list, "all") > lit(0))
        entries = df.where(non_empty_map).select(explode(entry_list).alias("_entry"))
        map_value_contains_null = bool(getattr(delta_type, "value_contains_null", True))
        if not map_value_contains_null:
            bad_count = entries.where(col("_entry").not_null() & col("_entry")["value"].is_null()).count_rows()
            if bad_count > 0:
                raise ValueError(f"MERGE produced {bad_count} NULL map value(s) for non-nullable Delta map {path!r}")
        val_type = delta_type.value_type
        if hasattr(val_type, "fields") or hasattr(val_type, "element_type") or hasattr(val_type, "value_type"):
            _check_nested_nullability(
                entries,
                col("_entry")["value"],
                val_type,
                nullable=map_value_contains_null,
                path=f"{path}.value",
                parent_guard=col("_entry").not_null(),
            )


def _validate_delta_nullability(output: DataFrame, delta_schema: object) -> None:
    """Validate top-level and nested Delta ``NOT NULL`` constraints before writing."""
    for field in delta_schema.fields:  # type: ignore[attr-defined]
        if field.name in output.column_names:
            _check_nested_nullability(
                output,
                col(field.name),
                field.type,
                nullable=field.nullable,
                path=field.name,
            )


def build_rewrite_dataframe_from_plan(
    source: DataFrame,
    target_touched: DataFrame,
    plan: MergePlan,
    column_names: Sequence[str],
    *,
    target_dtypes: Mapping[str, DataType] | None = None,
    precomputed_matched_source_ids: DataFrame | None = None,
) -> tuple[DataFrame | None, int, int, int, int]:
    """Build rewrite output by applying ordered merge clauses in a single pass.

    Args:
        source: Source DataFrame (unprefixed columns; may carry ``SOURCE_ROW_ID_COLUMN``).
        target_touched: Touched target rows (unprefixed columns).
        plan: Resolved merge plan.
        column_names: Output columns in target Delta schema order.
        target_dtypes: Optional target column Daft types for casting/alignment.
        precomputed_matched_source_ids: Optional single-column DataFrame
            (``_m_src_rid``) of all source row IDs that matched ``ON`` across
            the full target table (used when unchanged matched files were
            skipped during discovery).

    Returns:
        ``(output_df_or_none, num_updated, num_inserted, num_copied, num_deleted)``.
    """
    cols = list(column_names)
    keys = list(plan.merge_keys)
    for key in keys:
        if key not in source.column_names:
            raise ValueError(f"source is missing merge key column(s): {[key]}")
        if key not in target_touched.column_names:
            raise ValueError(f"target is missing merge key column(s): {[key]}")

    _validate_all_clause_source_columns(plan, source.column_names, cols)
    assert_no_reserved_merge_columns(cols, side="target")

    if target_dtypes is None:
        t_schema = target_touched.schema()
        s_schema = source.schema()
        dtypes: dict[str, DataType] = {}
        for c in cols:
            if c in target_touched.column_names:
                dtypes[c] = t_schema[c].dtype
            elif c in source.column_names:
                dtypes[c] = s_schema[c].dtype
            else:
                raise ValueError(f"cannot determine dtype for output column {c!r}")
    else:
        dtypes = dict(target_dtypes)

    if SOURCE_ROW_ID_COLUMN in source.column_names:
        src_with_id = source
    else:
        src_with_id = source.with_column(SOURCE_ROW_ID_COLUMN, monotonically_increasing_id()).collect()

    source_data_cols = [c for c in src_with_id.column_names if c != SOURCE_ROW_ID_COLUMN]

    tgt = target_touched
    for c in cols:
        if c not in tgt.column_names:
            tgt = tgt.with_column(c, lit(None).cast(dtypes[c]))
    tgt_with_id = tgt.select(*cols).with_column(TARGET_ROW_ID_COLUMN, monotonically_increasing_id()).collect()

    source_p = src_with_id.select(
        *[col(c).alias(prefix_column("source", c)) for c in source_data_cols],
        col(SOURCE_ROW_ID_COLUMN),
    )
    target_p = tgt_with_id.select(
        *[col(c).alias(prefix_column("target", c)) for c in cols],
        col(TARGET_ROW_ID_COLUMN),
    )

    left_on = [prefix_column("source", k) for k in keys]
    right_on = [prefix_column("target", k) for k in keys]

    # Full-predicate join; unmatched_target & unmatched_source derive from the same matched set.
    matched = source_p.join(
        target_p,
        left_on=left_on,  # type: ignore[arg-type]
        right_on=right_on,  # type: ignore[arg-type]
        how="inner",
    )
    if plan.merge_predicate_filter:
        matched = matched.where(sql_expr(rewrite_merge_sql(plan.merge_predicate_filter)))

    # Materialize only narrow 2-column row-ID pairs (never full-width matched rows).
    matched_id_pairs = matched.select(col(TARGET_ROW_ID_COLUMN), col(SOURCE_ROW_ID_COLUMN)).collect()

    if not plan.allow_multiple_matches:
        dup_count = (
            matched_id_pairs.groupby(TARGET_ROW_ID_COLUMN)
            .agg(col(TARGET_ROW_ID_COLUMN).count().alias("_mc"))
            .where(col("_mc") > lit(1))
            .count_rows()
        )
        if dup_count > 0:
            raise DeltaMergeMultipleMatchesError(
                "MERGE matched multiple source rows to the same target row; "
                "this is only allowed for unconditional delete-only merges."
            )

    matched_tgt_ids = matched_id_pairs.select(col(TARGET_ROW_ID_COLUMN).alias("_m_tgt_rid")).distinct()
    if precomputed_matched_source_ids is not None:
        matched_src_ids = precomputed_matched_source_ids
    else:
        matched_src_ids = matched_id_pairs.select(col(SOURCE_ROW_ID_COLUMN).alias("_m_src_rid")).distinct()

    unmatched_target = target_p.join(
        matched_tgt_ids,
        left_on=[TARGET_ROW_ID_COLUMN],
        right_on=["_m_tgt_rid"],
        how="anti",
    )
    unmatched_source = source_p.join(
        matched_src_ids,
        left_on=[SOURCE_ROW_ID_COLUMN],
        right_on=["_m_src_rid"],
        how="anti",
    )

    matched_clauses = [c for c in plan.clauses if c.kind in ("matched_update", "matched_delete")]
    nmbs_clauses = [
        c for c in plan.clauses if c.kind in ("not_matched_by_source_update", "not_matched_by_source_delete")
    ]
    insert_clauses = [c for c in plan.clauses if c.kind == "not_matched_insert"]

    # Bind matched projection to the exact materialized match pairs so ON is
    # evaluated once and validation, unmatched anti-joins, and writes agree.
    matched_bound = matched_id_pairs.join(
        source_p,
        on=[SOURCE_ROW_ID_COLUMN],
        how="inner",
    ).join(
        target_p,
        on=[TARGET_ROW_ID_COLUMN],
        how="inner",
    )

    delete_only_matched = all(c.kind == "matched_delete" for c in matched_clauses)
    if plan.allow_multiple_matches and delete_only_matched:
        matched_out = _project_matched_delete_only_dedup(matched_bound, target_p, matched_clauses, cols, dtypes)
    else:
        matched_out = _project_matched_single_pass(matched_bound, matched_clauses, cols, dtypes)
    nmbs_out = _project_nmbs_single_pass(unmatched_target, nmbs_clauses, cols, dtypes)
    insert_out = _project_inserts_single_pass(unmatched_source, insert_clauses, cols, dtypes)

    staged = matched_out.concat(nmbs_out)
    if insert_out is not None:
        staged = staged.concat(insert_out)
    staged = staged.collect()

    cast_errors = staged.where((col(ACTION_TAG_COLUMN) != lit("delete")) & col(_CAST_ERR_COL)).count_rows()
    if cast_errors > 0:
        raise ValueError(
            f"MERGE cast failed on {cast_errors} row(s): non-null value converted to NULL "
            "(numeric overflow or invalid type conversion)"
        )

    counts_dict = staged.groupby(ACTION_TAG_COLUMN).agg(col(ACTION_TAG_COLUMN).count().alias("_n")).to_pydict()
    counts = dict(zip(counts_dict.get(ACTION_TAG_COLUMN, []), counts_dict.get("_n", [])))
    n_upd = int(counts.get("update", 0))
    n_ins = int(counts.get("insert", 0))
    n_copy = int(counts.get("copy", 0))
    n_del = int(counts.get("delete", 0))

    if n_upd + n_ins + n_copy == 0:
        return None, n_upd, n_ins, n_copy, n_del

    # Insert-only effective outcome: no target row changed, so emit inserts only without removing target files.
    if n_upd == 0 and n_del == 0 and n_ins > 0:
        return staged.where(col(ACTION_TAG_COLUMN) == lit("insert")).select(*cols), 0, n_ins, 0, 0

    output = staged.where(col(ACTION_TAG_COLUMN) != lit("delete")).select(*cols)
    return output, n_upd, n_ins, n_copy, n_del


def build_rewrite_dataframe(
    source: DataFrame,
    target_touched: DataFrame,
    merge_keys: Sequence[str],
    column_names: Sequence[str],
    *,
    when_matched: Literal["update"] = "update",
    when_not_matched: Literal["insert", "ignore"] = "insert",
) -> tuple[DataFrame | None, int, int, int]:
    """Wrapper around ``build_rewrite_dataframe_from_plan`` for shorthand options."""
    plan = resolve_merge_plan(
        merge_keys=merge_keys,
        when_matched=when_matched,
        when_not_matched=when_not_matched,
    )
    out, n_upd, n_ins, n_copy, _n_del = build_rewrite_dataframe_from_plan(source, target_touched, plan, column_names)
    return out, n_upd, n_ins, n_copy


def rewrite_touched_files_daft(
    source: DataFrame,
    table: DeltaTable | str,
    merge_keys: Sequence[str] | None = None,
    touched_relative_paths: Sequence[str] = (),
    *,
    plan: MergePlan | None = None,
    storage_options: dict[str, str] | None = None,
    io_config: IOConfig | None = None,
    when_matched: Literal["update"] = "update",
    when_not_matched: Literal["insert", "ignore"] = "insert",
    precomputed_matched_source_ids: DataFrame | None = None,
) -> RewriteResult:
    """Rewrite touched files via single-pass Daft clauses and Daft's Delta writer.

    Args:
        source: Source DataFrame.
        table: Pinned target ``DeltaTable`` or URI.
        merge_keys: Join keys when ``plan`` is omitted.
        touched_relative_paths: Relative Delta paths to rewrite.
        plan: Optional resolved ``MergePlan``.
        storage_options: delta-rs options when ``table`` is a URI.
        io_config: Optional Daft IO config.
        when_matched: Matched action shorthand when ``plan`` is None.
        when_not_matched: Unmatched source shorthand when ``plan`` is None.
        precomputed_matched_source_ids: Optional runner-side DataFrame of all
            ``ON``-matched source row IDs from discovery.

    Returns:
        ``RewriteResult`` with writer-produced ``AddAction`` entries and paths to remove.
    """
    if plan is None:
        if not merge_keys:
            raise ValueError("merge_keys or plan is required")
        plan = resolve_merge_plan(
            merge_keys=merge_keys,
            when_matched=when_matched,
            when_not_matched=when_not_matched,
        )

    dt = table if isinstance(table, DeltaTable) else DeltaTable(table, storage_options=storage_options)
    src_data_cols = [c for c in source.column_names if c != SOURCE_ROW_ID_COLUMN]
    assert_table_supported_for_merge(dt, merge_schema=plan.merge_schema, source_columns=src_data_cols)
    read_version = dt.version()
    partition_columns = list(dt.metadata().partition_columns)
    cols, dtypes = _target_schema_and_dtypes(dt)

    remove_paths = tuple(touched_relative_paths)
    if remove_paths:
        require_remove_action_support()

    target_touched = DeltaLakeMergeDataSource(
        dt,
        io_config=io_config,
        include_file_path_column=False,
        include_relative_paths=set(remove_paths),
    ).read()

    output, n_upd, n_ins, n_copy, n_del = build_rewrite_dataframe_from_plan(
        source,
        target_touched,
        plan,
        cols,
        target_dtypes=dtypes,
        precomputed_matched_source_ids=precomputed_matched_source_ids,
    )

    if n_upd == 0 and n_ins == 0 and n_del == 0:
        return RewriteResult(
            add_actions=(),
            remove_relative_paths=(),
            num_updated=0,
            num_inserted=0,
            num_copied=n_copy,
            output_relative_paths=(),
            num_deleted=0,
            commit_schema=None,
            read_version=read_version,
            staged_full_paths=(),
        )

    effective_remove_paths = () if (n_upd == 0 and n_del == 0) else remove_paths
    if effective_remove_paths:
        assert_remove_paths_roundtrip(effective_remove_paths)

    if output is None:
        return RewriteResult(
            add_actions=(),
            remove_relative_paths=effective_remove_paths,
            num_updated=n_upd,
            num_inserted=n_ins,
            num_copied=n_copy,
            output_relative_paths=(),
            num_deleted=n_del,
            commit_schema=None,
            read_version=read_version,
            staged_full_paths=(),
        )

    _validate_delta_nullability(output, dt.schema())

    resolved_io = get_context().daft_planning_config.default_io_config if io_config is None else io_config
    parsed_table_uri = urlparse(dt.table_uri)
    write_table_uri = url2pathname(parsed_table_uri.path) if parsed_table_uri.scheme.lower() == "file" else dt.table_uri
    builder = output._builder.write_deltalake(
        write_table_uri,
        "append",
        read_version + 1,
        True,
        io_config=resolved_io,
        partition_cols=partition_columns or None,
    )
    write_df = DataFrame(builder)
    write_df.collect()
    write_result = write_df.to_pydict()
    add_actions = tuple(write_result.get("add_action", ()))
    if not add_actions:
        raise RuntimeError("Delta writer returned no AddActions for non-empty MERGE output")

    rel_written = tuple(a.path for a in add_actions)
    return RewriteResult(
        add_actions=add_actions,
        remove_relative_paths=effective_remove_paths,
        num_updated=n_upd,
        num_inserted=n_ins,
        num_copied=n_copy,
        output_relative_paths=rel_written,
        num_deleted=n_del,
        commit_schema=None,
        read_version=read_version,
        staged_full_paths=rel_written,
    )


def plan_merge_rewrite_daft(
    source: DataFrame,
    table: DeltaTable | str,
    merge_keys: Sequence[str] | None = None,
    *,
    plan: MergePlan | None = None,
    storage_options: dict[str, str] | None = None,
    io_config: IOConfig | None = None,
    when_matched: Literal["update"] = "update",
    when_not_matched: Literal["insert", "ignore"] = "insert",
    allow_multiple_matches: bool = False,
    touched: TouchedFilesResult | None = None,
) -> tuple[TouchedFilesResult, RewriteResult]:
    """Run Daft discovery (optional) then rewrite against one pinned snapshot."""
    if plan is None:
        plan = resolve_merge_plan(
            merge_keys=merge_keys,
            when_matched=when_matched,
            when_not_matched=when_not_matched,
            allow_multiple_matches=allow_multiple_matches,
        )

    dt = table if isinstance(table, DeltaTable) else DeltaTable(table, storage_options=storage_options)
    target_cols = [f.name for f in dt.schema().fields]
    src_data_cols = [c for c in source.column_names if c != SOURCE_ROW_ID_COLUMN]
    assert_table_supported_for_merge(dt, merge_schema=plan.merge_schema, source_columns=src_data_cols)
    from daft.io.delta_lake.merge_plan import _validate_assignment_target_columns

    assert_no_reserved_merge_columns(target_cols, side="target")
    assert_no_reserved_merge_columns(src_data_cols, side="source")
    _validate_all_clause_source_columns(plan, src_data_cols, target_cols)
    _validate_assignment_target_columns(plan.clauses, target_cols)

    # Project to referenced source columns and attach stable row ID once on the runner.
    if SOURCE_ROW_ID_COLUMN in source.column_names:
        source_mat = source
    else:
        ref_cols = referenced_source_columns(plan, source.column_names, target_cols)
        source_mat = source.select(*ref_cols).with_column(SOURCE_ROW_ID_COLUMN, monotonically_increasing_id()).collect()

    if touched is None:
        from daft.io.delta_lake.merge_touched_daft import find_touched_files_daft

        matched_clauses = [c for c in plan.clauses if c.kind in ("matched_update", "matched_delete")]
        matched_conditions = [c.condition for c in matched_clauses]
        nmbs_clauses = [
            c for c in plan.clauses if c.kind in ("not_matched_by_source_update", "not_matched_by_source_delete")
        ]
        nmbs_conditions = [c.condition for c in nmbs_clauses] if nmbs_clauses else None
        has_inserts = any(c.kind == "not_matched_insert" for c in plan.clauses)
        insert_only_matched = bool(matched_clauses) is False

        touched = find_touched_files_daft(
            source_mat,
            dt,
            plan.merge_keys,
            storage_options=storage_options,
            io_config=io_config,
            allow_multiple_matches=plan.allow_multiple_matches,
            merge_predicate_filter=plan.merge_predicate_filter,
            target_pushdown_filter=plan.target_pushdown_filter,
            matched_conditions=matched_conditions,
            nmbs_conditions=nmbs_conditions,
            source_row_id_col=SOURCE_ROW_ID_COLUMN,
            collect_matched_source_ids=has_inserts,
            insert_only_matched=insert_only_matched,
        )

    precomputed_src_ids = touched.matched_source_ids if isinstance(touched.matched_source_ids, DataFrame) else None
    rewritten = rewrite_touched_files_daft(
        source_mat,
        dt,
        merge_keys=list(plan.merge_keys),
        touched_relative_paths=touched.relative_paths,
        plan=plan,
        storage_options=storage_options,
        io_config=io_config,
        precomputed_matched_source_ids=precomputed_src_ids,
    )
    return touched, rewritten


__all__ = [
    "build_rewrite_dataframe",
    "build_rewrite_dataframe_from_plan",
    "plan_merge_rewrite_daft",
    "rewrite_touched_files_daft",
]
