"""Shared column names and constants for distributed Delta MERGE."""

from __future__ import annotations

from collections.abc import Sequence

# Internal columns attached during MERGE scans/rewrites (lowercase-checked for collisions).
FILE_PATH_COLUMN = "_daft_delta_file_path"
TARGET_ROW_ID_COLUMN = "_daft_delta_target_row_id"
SOURCE_ROW_ID_COLUMN = "_daft_delta_source_row_id"
CLAUSE_INDEX_COLUMN = "_daft_delta_clause_idx"
ACTION_TAG_COLUMN = "_daft_delta_merge_action"

_RESERVED_MERGE_COLUMN_NAMES = frozenset(
    {
        FILE_PATH_COLUMN.lower(),
        TARGET_ROW_ID_COLUMN.lower(),
        SOURCE_ROW_ID_COLUMN.lower(),
        CLAUSE_INDEX_COLUMN.lower(),
        ACTION_TAG_COLUMN.lower(),
    }
)


def assert_no_reserved_merge_columns(column_names: Sequence[str], *, side: str) -> None:
    """Raise when user columns collide with MERGE internal column names (lowercased)."""
    for name in column_names:
        if name.lower() in _RESERVED_MERGE_COLUMN_NAMES:
            raise ValueError(f"{side} column name collides with reserved MERGE internal column: {name!r}")


__all__ = [
    "ACTION_TAG_COLUMN",
    "CLAUSE_INDEX_COLUMN",
    "FILE_PATH_COLUMN",
    "SOURCE_ROW_ID_COLUMN",
    "TARGET_ROW_ID_COLUMN",
    "assert_no_reserved_merge_columns",
]
