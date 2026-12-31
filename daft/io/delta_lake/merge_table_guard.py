"""Validation checks for Delta table features unsupported by MERGE."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from urllib.parse import unquote

import pyarrow as pa  # noqa: TID253

if TYPE_CHECKING:
    from deltalake import DeltaTable

# Matches delta-rs crates/core/src/kernel/models/actions.rs::serde_path::INVALID.
_DELTA_RS_ENCODE_ASCII_BYTES = frozenset(b' "#%*<>?[\\]^`{|}')

_UNSUPPORTED_FIELD_METADATA_KEYS = frozenset(
    {
        "delta.invariants",
        "delta.generationexpression",
        "delta.identity.start",
        "delta.identity.step",
        "delta.identity.allowexplicitinsert",
        "delta.columnmapping.id",
        "delta.columnmapping.physicalname",
    }
)

_UNSUPPORTED_PROTOCOL_FEATURES = frozenset(
    {
        "deletionvectors",
        "columnmapping",
        "generatedcolumns",
        "identitycolumns",
        "invariants",
        "changedatafeed",
    }
)


class DeltaMergeUnsupportedTableError(RuntimeError):
    """Raised when the target table uses features MERGE does not support safely."""


def _find_unsupported_field_metadata(delta_type: object, prefix: str = "") -> list[str]:
    """Recursively inspect Delta schema fields for unsupported column metadata."""
    hits: list[str] = []
    if hasattr(delta_type, "fields"):
        for field in delta_type.fields:
            path = f"{prefix}.{field.name}" if prefix else field.name
            metadata = getattr(field, "metadata", None) or {}
            for key in metadata:
                key_l = str(key).lower()
                if key_l in _UNSUPPORTED_FIELD_METADATA_KEYS or key_l.startswith("delta.invariants."):
                    hits.append(f"{path}:{key}")
            hits.extend(_find_unsupported_field_metadata(field.type, path))
    elif hasattr(delta_type, "element_type"):
        elem_path = f"{prefix}[]" if prefix else "[]"
        hits.extend(_find_unsupported_field_metadata(delta_type.element_type, elem_path))
    elif hasattr(delta_type, "key_type") and hasattr(delta_type, "value_type"):
        hits.extend(_find_unsupported_field_metadata(delta_type.key_type, f"{prefix}.key"))
        hits.extend(_find_unsupported_field_metadata(delta_type.value_type, f"{prefix}.value"))
    return hits


def assert_table_supported_for_merge(
    table: DeltaTable,
    *,
    merge_schema: bool = False,
    source_columns: Sequence[str] | None = None,
) -> None:
    """Validate that the target Delta table uses only features supported by MERGE.

    Args:
        table: Open target Delta table at the read snapshot.
        merge_schema: Whether the caller opted into schema evolution.
        source_columns: Optional source column names (used to detect schema additions).

    Raises:
        DeltaMergeUnsupportedTableError: Append-only, deletion vectors, CHECK
            constraints, column invariants, generated/identity columns, column
            mapping, change data feed, or non-atomic schema evolution.
    """
    meta = table.metadata()
    config = meta.configuration or {}

    if config.get("delta.appendOnly", "false").lower() == "true":
        raise DeltaMergeUnsupportedTableError("MERGE cannot run on append-only tables (delta.appendOnly=true)")

    cm_mode = config.get("delta.columnMapping.mode", "none").lower()
    if cm_mode != "none":
        raise DeltaMergeUnsupportedTableError(
            f"MERGE does not yet support Delta column mapping (delta.columnMapping.mode={cm_mode!r})"
        )

    constraints = [k for k in config if k.lower().startswith("delta.constraints.")]
    if constraints:
        raise DeltaMergeUnsupportedTableError(
            f"MERGE does not yet enforce Delta CHECK constraints: {sorted(constraints)}"
        )

    if config.get("delta.enableChangeDataFeed", "false").lower() == "true":
        raise DeltaMergeUnsupportedTableError(
            "MERGE does not yet emit Delta Change Data Feed files (delta.enableChangeDataFeed=true)"
        )

    proto = table.protocol()
    active_features = {f.lower() for f in (*(proto.reader_features or ()), *(proto.writer_features or ()))}
    blocked = sorted(active_features & _UNSUPPORTED_PROTOCOL_FEATURES)
    if blocked:
        raise DeltaMergeUnsupportedTableError(f"MERGE does not support Delta table feature(s): {blocked}")

    schema = table.schema()
    part_cols_lower = {c.lower() for c in (meta.partition_columns or ())}
    for field in schema.fields:
        if field.name.lower() in part_cols_lower:
            ftype = getattr(field.type, "type", str(field.type))
            if str(ftype).lower() == "binary":
                raise DeltaMergeUnsupportedTableError(
                    f"MERGE does not support binary partition column {field.name!r} "
                    "(matches DataFrame.write_deltalake restriction)"
                )

    field_meta_hits = _find_unsupported_field_metadata(schema)
    if field_meta_hits:
        raise DeltaMergeUnsupportedTableError(
            f"MERGE does not support Delta column metadata rules (invariants/generated/identity/mapping): "
            f"{sorted(field_meta_hits)}"
        )

    dv_enabled = config.get("delta.enableDeletionVectors", "false").lower() == "true"
    add_actions = pa.table(table.get_add_actions())
    has_dv_col = "deletionVector" in add_actions.column_names
    if dv_enabled or has_dv_col:
        raise DeltaMergeUnsupportedTableError("MERGE does not support Delta tables with deletion vectors enabled")

    if merge_schema and source_columns is not None:
        existing = {f.name.lower() for f in schema.fields}
        new_cols = [c for c in source_columns if c.lower() not in existing]
        if new_cols:
            raise DeltaMergeUnsupportedTableError(
                f"MERGE schema evolution for new columns {new_cols!r} is not supported yet because "
                "deltalake.create_write_transaction(mode='append') cannot atomically commit "
                "metadata schema updates together with Add/Remove file actions"
            )


def _delta_rs_encode_path(path: str) -> str:
    """Replicate delta-rs ``serde_path::encode_path`` for RemoveAction round-trip checks."""
    out: list[str] = []
    for byte in path.encode("utf-8"):
        if byte <= 0x1F or byte >= 0x7F or byte in _DELTA_RS_ENCODE_ASCII_BYTES:
            out.append(f"%{byte:02X}")
        else:
            out.append(chr(byte))
    return "".join(out)


def assert_remove_paths_roundtrip(relative_paths: Sequence[str]) -> None:
    """Reject Delta log paths that delta-rs ``RemoveAction`` cannot serialize verbatim.

    ``deltalake.transaction.RemoveAction`` unconditionally re-encodes ``path`` via
    ``serde_path::encode_path`` on commit. Alternate valid URI spellings written by
    other Delta engines (for example ``%41.parquet`` or ``with%2Bplus.parquet``)
    would serialize to a different tombstone path and leave the original AddFile
    active. Checking before staging prevents orphaned Parquet uploads.
    """
    unsupported: list[str] = []
    for raw_path in relative_paths:
        try:
            decoded = unquote(raw_path, errors="strict")
        except UnicodeDecodeError:
            unsupported.append(raw_path)
            continue
        if _delta_rs_encode_path(decoded) != raw_path:
            unsupported.append(raw_path)
    if unsupported:
        sample = unsupported[:5]
        raise DeltaMergeUnsupportedTableError(
            "MERGE cannot safely remove Delta log file path(s) with alternate URI encoding "
            f"that deltalake RemoveAction does not round-trip verbatim: {sample!r}"
        )


__all__ = [
    "DeltaMergeUnsupportedTableError",
    "assert_remove_paths_roundtrip",
    "assert_table_supported_for_merge",
]
