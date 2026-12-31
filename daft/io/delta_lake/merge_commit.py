"""Phase-3 of distributed Delta MERGE: atomic snapshot-bound Add+Remove commit.

Takes a phase-2 ``RewriteResult`` (or runs phase-1+2 via ``merge_into`` /
``merge_into_dataframe``) and commits against the exact read snapshot with
``CommitProperties(max_commit_retries=0)`` so any intervening write (including
concurrent insert-only appends) fails atomically with ``CommitFailedError``
instead of silently rebasing. Requires ``deltalake>=1.6.4`` for
``RemoveAction`` support (prefer ``>=1.6.6``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Literal
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import pyarrow as pa  # noqa: TID253
from deltalake import CommitProperties, DeltaTable
from deltalake.exceptions import CommitFailedError, DeltaError

logger = logging.getLogger(__name__)

_ATTEMPT_ID_KEY = "daftMergeAttemptId"

try:
    from deltalake.transaction import RemoveAction

    _HAS_REMOVE_ACTION = True
except ImportError:  # pragma: no cover
    RemoveAction = None
    _HAS_REMOVE_ACTION = False

try:
    from .merge_rewrite import RewriteResult, plan_merge_rewrite
    from .merge_table_guard import assert_remove_paths_roundtrip, assert_table_supported_for_merge
    from .merge_touched_files import TouchedFilesResult
except ImportError:  # pragma: no cover
    from merge_rewrite import RewriteResult, plan_merge_rewrite  # type: ignore[no-redef]  # noqa: TC002
    from merge_table_guard import (  # type: ignore[no-redef]
        assert_remove_paths_roundtrip,
        assert_table_supported_for_merge,
    )
    from merge_touched_files import TouchedFilesResult  # type: ignore[no-redef]  # noqa: TC002


class DeltaMergeCommitUnsupportedError(RuntimeError):
    """Raised when the installed deltalake cannot commit RemoveActions."""


class DeltaMergeSnapshotChangedError(RuntimeError):
    """Raised when the table version changed since the MERGE plan was built."""


@dataclass(frozen=True)
class MergeCommitResult:
    """Outcome of a committed merge.

    Attributes:
        version: Table version after commit (unchanged on no-op).
        touched: Phase-1 discovery result.
        rewritten: Phase-2 rewrite result.
        committed: False when there was nothing to commit.
        commit_attempts: How many plan+commit attempts ran.
    """

    version: int
    touched: TouchedFilesResult
    rewritten: RewriteResult
    committed: bool
    commit_attempts: int


def require_remove_action_support() -> None:
    """Fail fast if RemoveAction is unavailable on this deltalake wheel."""
    if not _HAS_REMOVE_ACTION:
        raise DeltaMergeCommitUnsupportedError(
            "deltalake>=1.6.4 required for RemoveAction in create_write_transaction "
            "(prefer deltalake>=1.6.6; 1.6.5 was yanked on PyPI)"
        )


_DELTA_GENERATED_METADATA_KEYS = frozenset({"timestamp", "operation", "engineInfo"})
_DELTA_STRING_METADATA_KEYS = frozenset({"userId", "userName", "userMetadata"})
_DELTA_ISOLATION_LEVELS = frozenset({"Serializable", "WriteSerializable", "SnapshotIsolation"})


def _validate_serde_json_value(key: str, value: Any, depth: int = 0) -> None:
    """Validate that a parsed JSON value satisfies delta-rs ``serde_json`` constraints."""
    if depth > 120:
        raise ValueError(f"CommitProperties.custom_metadata value for {key!r} exceeds maximum JSON nesting depth")
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int):
        try:
            if not math.isfinite(float(value)):
                raise ValueError(f"CommitProperties.custom_metadata value for {key!r} has number out of JSON range")
        except OverflowError as exc:
            raise ValueError(
                f"CommitProperties.custom_metadata value for {key!r} has number out of JSON range"
            ) from exc
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"CommitProperties.custom_metadata value for {key!r} has non-finite float")
        return
    if isinstance(value, list):
        for item in value:
            _validate_serde_json_value(key, item, depth + 1)
        return
    if isinstance(value, dict):
        for sub_val in value.values():
            _validate_serde_json_value(key, sub_val, depth + 1)


def _validate_custom_metadata(custom_metadata: dict[str, Any] | None) -> None:
    """Validate caller commit metadata before staging any Parquet files.

    Matches delta-rs ``CommitProperties.custom_metadata`` and ``serde_json``
    rules plus Daft's reserved reconciliation keys so invalid metadata fails
    before any upload.
    """
    if custom_metadata is None:
        return
    if not isinstance(custom_metadata, Mapping):
        raise ValueError("CommitProperties.custom_metadata must be a mapping")
    for key, raw_val in custom_metadata.items():
        if not isinstance(key, str):
            raise ValueError("CommitProperties.custom_metadata keys must be strings")
        try:
            key.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError(f"CommitProperties.custom_metadata key must be valid UTF-8: {exc}") from exc
        if key == _ATTEMPT_ID_KEY or key.startswith("daft.idempotence-"):
            raise ValueError(f"custom_metadata key {key!r} is reserved")
        if key in _DELTA_GENERATED_METADATA_KEYS:
            raise ValueError(f"CommitProperties.custom_metadata key {key!r} is generated by delta-rs and cannot be set")
        try:
            encoded = json.dumps(raw_val, allow_nan=False, ensure_ascii=False)
            encoded.encode("utf-8", errors="strict")
            parsed = json.loads(encoded)
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise ValueError(
                f"CommitProperties.custom_metadata value for {key!r} must be JSON-serializable: {exc}"
            ) from exc

        _validate_serde_json_value(key, parsed)

        if key == "operationParameters" and not isinstance(parsed, dict):
            raise ValueError("CommitProperties.custom_metadata['operationParameters'] must be a JSON object")
        if key == "readVersion" and (isinstance(parsed, bool) or not isinstance(parsed, int) or parsed < 0):
            raise ValueError("CommitProperties.custom_metadata['readVersion'] must be a non-negative integer")
        if key in _DELTA_STRING_METADATA_KEYS and not isinstance(parsed, str):
            raise ValueError(f"CommitProperties.custom_metadata[{key!r}] must be a string")
        if key == "isolationLevel" and (not isinstance(parsed, str) or parsed not in _DELTA_ISOLATION_LEVELS):
            raise ValueError("CommitProperties.custom_metadata['isolationLevel'] must be a valid IsolationLevel string")
        if key == "isBlindAppend" and not isinstance(parsed, bool):
            raise ValueError("CommitProperties.custom_metadata['isBlindAppend'] must be a boolean")


def _build_commit_metadata(
    custom_metadata: dict[str, Any] | None,
    read_version: int,
    attempt_id: str,
) -> dict[str, Any]:
    """Merge caller commit metadata while protecting MERGE reconciliation keys."""
    _validate_custom_metadata(custom_metadata)
    merged: dict[str, Any] = dict(custom_metadata) if custom_metadata else {}
    merged["readVersion"] = int(read_version)
    merged[_ATTEMPT_ID_KEY] = attempt_id
    return merged


def _serialize_delta_partition_value(val: object) -> str | None:
    """Serialize a typed partition scalar using Delta Protocol string rules."""
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, datetime):
        if val.tzinfo is not None:
            return val.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return val.strftime("%Y-%m-%d %H:%M:%S.%f")
    if isinstance(val, date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, (bytes, bytearray)):
        return "".join(f"\\u{b:04x}" for b in val)
    return str(val)


def build_remove_actions(
    table: DeltaTable,
    relative_paths: Sequence[str],
    *,
    data_change: bool = True,
) -> list[object]:
    """Build ``RemoveAction`` entries for the given relative data-file paths.

    Args:
        table: Target ``DeltaTable`` pinned to the read snapshot.
        relative_paths: Paths to remove (from phase-2).
        data_change: Delta ``dataChange`` flag (True for MERGE rewrites).

    Returns:
        List of ``RemoveAction`` instances.
    """
    require_remove_action_support()
    assert RemoveAction is not None

    paths = list(relative_paths)
    if not paths:
        return []

    add_table = pa.table(table.get_add_actions())
    path_col = add_table.column("path").to_pylist()
    size_by_path: dict[str, int | None] = {}
    part_by_path: dict[str, dict[str, str | None] | None] = {}
    sizes = (
        add_table.column("size_bytes").to_pylist() if "size_bytes" in add_table.column_names else [None] * len(path_col)
    )

    partition_field = None
    for candidate in ("partition", "partition_values"):
        if candidate in add_table.column_names:
            partition_field = candidate
            break

    for i, path in enumerate(path_col):
        size_by_path[path] = sizes[i]
        if partition_field is None:
            part_by_path[path] = {}
        else:
            raw = add_table.column(partition_field)[i]
            try:
                raw_dict = raw.as_py() if hasattr(raw, "as_py") else dict(raw)
                part_by_path[path] = {str(k): _serialize_delta_partition_value(v) for k, v in (raw_dict or {}).items()}
            except (TypeError, ValueError):
                part_by_path[path] = {}

    ts = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    missing = [p for p in paths if p not in size_by_path]
    if missing:
        raise ValueError(f"remove paths not present in current snapshot: {missing}")

    assert_remove_paths_roundtrip(paths)

    # get_add_actions() returns the URI-encoded Delta log path, while RemoveAction
    # percent-encodes `path` again on serialization; pass the object-key form.
    return [
        RemoveAction(
            path=unquote(p, errors="strict"),
            data_change=data_change,
            deletion_timestamp=ts,
            size=size_by_path[p],
            partition_values=part_by_path.get(p) or {},
        )
        for p in paths
    ]


def _is_commit_conflict(exc: BaseException) -> bool:
    """Return True when ``exc`` looks like an optimistic-concurrency failure."""
    if isinstance(exc, (CommitFailedError, DeltaMergeSnapshotChangedError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "commit" in name or "conflict" in msg or "version" in msg and "already exists" in msg


def _resolve_table_uri_and_options(
    table: DeltaTable | str,
    storage_options: dict[str, str] | None,
) -> tuple[str, dict[str, str] | None]:
    """Extract ``(table_uri, merged_storage_options)`` from a ``DeltaTable`` or URI."""
    if isinstance(table, DeltaTable):
        merged = dict(getattr(table, "_storage_options", None) or {})
        if storage_options:
            merged.update(storage_options)
        return table.table_uri, merged or None
    return str(table), dict(storage_options) if storage_options else None


def _local_path_from_uri(table_uri: str) -> str | None:
    """Return the decoded local filesystem path for a local path or ``file://`` URI."""
    parsed = urlparse(table_uri)
    scheme = parsed.scheme.lower()
    if not scheme:
        return table_uri
    if scheme == "file":
        return url2pathname(parsed.path)
    return None


def _cleanup_staged_files(
    table_uri: str,
    relative_paths: Sequence[str],
    *,
    io_config: object | None = None,
) -> None:
    """Best-effort delete of uncommitted UUID Parquet files after a failed commit."""
    if not relative_paths:
        return

    local_root = _local_path_from_uri(table_uri)
    if local_root is not None:
        for rel in relative_paths:
            full = os.path.join(local_root, rel.lstrip("/"))
            try:
                if os.path.isfile(full):
                    os.remove(full)
            except OSError as exc:
                logger.debug("Local staged file cleanup failed for %s: %s", full, exc)
        return

    try:
        from daft.io.delta_lake.delta_lake_write import make_deltalake_fs

        fs = make_deltalake_fs(table_uri, io_config)  # type: ignore[arg-type]
        for rel in relative_paths:
            try:
                fs.delete_file(rel.lstrip("/"))
            except (OSError, RuntimeError) as exc:
                logger.debug("Best-effort staged file cleanup failed for %s: %s", rel, exc)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.debug("Staged file cleanup failed for %s: %s", table_uri, exc)


def _read_commit_json_actions(
    table_uri: str,
    expected_version: int,
    *,
    io_config: object | None = None,
) -> tuple[Literal["found", "missing", "error"], list[dict[str, Any]]]:
    """Read actions directly from ``_delta_log/{expected_version:020d}.json``.

    Avoids loading the full table snapshot manifest during conflict reconciliation.
    """
    rel_log = f"_delta_log/{expected_version:020d}.json"
    raw_bytes: bytes | None = None
    local_root = _local_path_from_uri(table_uri)

    if local_root is not None:
        full_path = os.path.join(local_root, rel_log)
        try:
            with open(full_path, "rb") as fh:
                raw_bytes = fh.read()
        except FileNotFoundError:
            return "missing", []
        except OSError:
            return "error", []
    elif io_config is not None:
        try:
            from daft.io.delta_lake.delta_lake_write import make_deltalake_fs

            fs = make_deltalake_fs(table_uri, io_config)  # type: ignore[arg-type]
            with fs.open_input_file(rel_log) as fh:
                raw_bytes = fh.read()
        except FileNotFoundError:
            return "missing", []
        except (ImportError, OSError, RuntimeError):
            return "error", []
    else:
        return "error", []

    try:
        actions: list[dict[str, Any]] = []
        for line in raw_bytes.decode("utf-8").splitlines():
            line = line.strip()
            if line:
                actions.append(json.loads(line))
        return "found", actions
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "error", []


def _reconcile_commit_outcome(
    table_uri: str,
    storage_options: dict[str, str] | None,
    read_version: int,
    attempt_id: str,
    output_relative_paths: Sequence[str],
    exc: BaseException,
    *,
    io_config: object | None = None,
) -> Literal["committed", "aborted", "unknown"]:
    """Determine whether an interrupted commit landed, aborted, or is ambiguous.

    Prevents staged-file cleanup from deleting data already referenced by a
    committed Delta log entry (for example when checkpoint writing fails after
    the commit JSON lands, or when a network response is lost after commit).
    """
    expected_version = read_version + 1

    # Fast path: inspect only the single expected commit JSON without loading the full manifest.
    # A missing standalone JSON cannot prove abort because log pruning may have replaced it
    # with a checkpoint; fall through to the checkpoint-backed DeltaTable snapshot check.
    probe_status, actions = _read_commit_json_actions(table_uri, expected_version, io_config=io_config)
    if probe_status == "found":
        for entry in actions:
            commit_info = entry.get("commitInfo")
            if isinstance(commit_info, dict) and commit_info.get(_ATTEMPT_ID_KEY) == attempt_id:
                return "committed"
        if output_relative_paths:
            commit_add_paths = {
                entry["add"]["path"]
                for entry in actions
                if isinstance(entry.get("add"), dict) and isinstance(entry["add"].get("path"), str)
            }
            if commit_add_paths:
                decoded_adds = {unquote(ap) for ap in commit_add_paths}
                if any(p in commit_add_paths or unquote(p) in decoded_adds for p in output_relative_paths):
                    return "committed"
        return "aborted"

    # Fallback when direct commit JSON is missing (e.g. pruned after checkpoint) or unreadable.
    try:
        fresh = DeltaTable(table_uri, storage_options=storage_options)
        latest_version = fresh.version()
    except (DeltaError, OSError, RuntimeError) as probe_err:
        logger.warning("Unable to inspect Delta log to reconcile commit at version %d: %s", expected_version, probe_err)
        return "unknown"

    if latest_version >= expected_version:
        try:
            history = fresh.history(limit=max(10, latest_version - read_version + 5))
            for entry in history:
                if entry.get("version") == expected_version and entry.get(_ATTEMPT_ID_KEY) == attempt_id:
                    return "committed"
        except (DeltaError, OSError, RuntimeError) as hist_err:
            logger.warning("Unable to read Delta history to reconcile version %d: %s", expected_version, hist_err)
            return "unknown"

        if not output_relative_paths:
            # Without the standalone commit JSON or staged output paths, history() alone
            # cannot distinguish a pruned checkpointed commit from another writer.
            return "unknown"

        try:
            at_expected = (
                fresh
                if latest_version == expected_version
                else DeltaTable(table_uri, version=expected_version, storage_options=storage_options)
            )
            active_paths = set(pa.table(at_expected.get_add_actions()).column("path").to_pylist())
            decoded_active = {unquote(ap) for ap in active_paths}
            if any(p in active_paths or unquote(p) in decoded_active for p in output_relative_paths):
                return "committed"
        except (DeltaError, OSError, RuntimeError) as act_err:
            logger.warning("Unable to read AddActions for version %d: %s", expected_version, act_err)
            return "unknown"

        # Another transaction committed expected_version and none of our files are referenced.
        return "aborted"

    # Table is still at read_version: only treat as confirmed abort for explicit commit failures.
    if isinstance(exc, CommitFailedError):
        return "aborted"
    return "unknown"


def commit_rewrite_result(
    table: DeltaTable | str,
    rewritten: RewriteResult,
    *,
    storage_options: dict[str, str] | None = None,
    io_config: object | None = None,
    max_retries: int = 1,
    initial_backoff_sec: float = 0.05,
    attempt_id: str | None = None,
    custom_metadata: dict[str, Any] | None = None,
    _reconciled_outcome_out: list[Literal["committed", "aborted", "unknown"]] | None = None,
) -> tuple[int, int, bool]:
    """Commit ``RewriteResult`` atomically against the read snapshot.

    Uses ``CommitProperties(max_commit_retries=0)`` on a snapshot pinned to
    ``rewritten.read_version`` so delta-rs attempts to write exactly
    ``read_version + 1`` and raises ``CommitFailedError`` immediately if any
    intervening commit landed.

    Args:
        table: Target ``DeltaTable`` or URI.
        rewritten: Output of the rewrite stage.
        storage_options: Storage options when ``table`` is a URI.
        io_config: Optional Daft ``IOConfig`` used for direct commit-log probes.
        max_retries: Retries on conflict (default 1; callers replan on conflict).
        initial_backoff_sec: Base delay before retry.
        attempt_id: Optional unique commit attempt ID for log reconciliation.
        custom_metadata: Optional user commit metadata forwarded to Delta history.

    Returns:
        ``(version, attempts, committed)``.
    """
    try:
        _validate_custom_metadata(custom_metadata)
        if rewritten.remove_relative_paths:
            require_remove_action_support()

        table_uri, resolved_opts = _resolve_table_uri_and_options(table, storage_options)
        if rewritten.read_version is not None:
            commit_dt = DeltaTable(table_uri, version=rewritten.read_version, storage_options=resolved_opts)
        elif isinstance(table, DeltaTable):
            commit_dt = table
        else:
            commit_dt = DeltaTable(table_uri, storage_options=resolved_opts)

        assert_table_supported_for_merge(commit_dt)

        if not rewritten.add_actions and not rewritten.remove_relative_paths:
            return commit_dt.version(), 0, False

        read_version = commit_dt.version()
        partition_by = list(commit_dt.metadata().partition_columns) or None
        commit_attempt_id = attempt_id or str(uuid.uuid4())
        commit_metadata = _build_commit_metadata(custom_metadata, read_version, commit_attempt_id)
    except Exception:
        if _reconciled_outcome_out is not None:
            _reconciled_outcome_out.append("aborted")
        raise

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            snap = (
                commit_dt
                if attempt == 1
                else DeltaTable(table_uri, version=read_version, storage_options=resolved_opts)
            )
            live_actions: list[object] = list(rewritten.add_actions)
            if rewritten.remove_relative_paths:
                live_actions.extend(build_remove_actions(snap, rewritten.remove_relative_paths))

            commit_props = CommitProperties(
                max_commit_retries=0,
                custom_metadata=commit_metadata,
            )
        except Exception:
            if _reconciled_outcome_out is not None:
                _reconciled_outcome_out.append("aborted")
            raise

        try:
            snap.create_write_transaction(
                live_actions,
                mode="append",
                schema=snap.schema(),
                partition_by=partition_by,
                commit_properties=commit_props,
            )
            return read_version + 1, attempt, True
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("CommitProperties.custom_metadata"):
                if _reconciled_outcome_out is not None:
                    _reconciled_outcome_out.append("aborted")
                raise
            try:
                outcome = _reconcile_commit_outcome(
                    table_uri,
                    resolved_opts,
                    read_version,
                    commit_attempt_id,
                    rewritten.output_relative_paths,
                    exc,
                    io_config=io_config,
                )
            except Exception as reconcile_err:
                logger.warning(
                    "Commit reconciliation failed for version %d; preserving staged files: %s",
                    read_version + 1,
                    reconcile_err,
                )
                outcome = "unknown"
            if outcome == "committed":
                logger.warning(
                    "Delta MERGE commit landed at version %d before post-commit error: %s",
                    read_version + 1,
                    exc,
                )
                return read_version + 1, attempt, True
            if _reconciled_outcome_out is not None:
                _reconciled_outcome_out.append(outcome)
            if outcome != "aborted" or not _is_commit_conflict(exc):
                raise
            last_err = exc
            if attempt >= max_retries:
                break
            time.sleep(initial_backoff_sec * (2 ** (attempt - 1)))

    assert last_err is not None
    raise last_err


def merge_into(
    source: pa.Table,
    table: DeltaTable | str,
    merge_keys: Sequence[str],
    *,
    storage_options: dict[str, str] | None = None,
    when_matched: Literal["update"] = "update",
    when_not_matched: Literal["insert", "ignore"] = "insert",
    allow_multiple_matches: bool = False,
    max_retries: int = 3,
    initial_backoff_sec: float = 0.05,
    touched: TouchedFilesResult | None = None,
    custom_metadata: dict[str, Any] | None = None,
) -> MergeCommitResult:
    """Run discovery, rewrite, and atomic commit for a Delta MERGE (PyArrow path)."""
    _validate_custom_metadata(custom_metadata)
    table_uri, resolved_opts = _resolve_table_uri_and_options(table, storage_options)
    last_err: Exception | None = None
    touched_out: TouchedFilesResult | None = None
    rewritten: RewriteResult | None = None

    for attempt in range(1, max_retries + 1):
        read_dt = DeltaTable(table_uri, storage_options=resolved_opts)
        assert_table_supported_for_merge(read_dt)

        plan_touched = touched if attempt == 1 else None
        touched_out, rewritten = plan_merge_rewrite(
            source,
            read_dt,
            merge_keys,
            storage_options=resolved_opts,
            when_matched=when_matched,
            when_not_matched=when_not_matched,
            allow_multiple_matches=allow_multiple_matches,
            touched=plan_touched,
        )
        attempt_id = str(uuid.uuid4())
        outcome_box: list[Literal["committed", "aborted", "unknown"]] = []
        try:
            version, _, committed = commit_rewrite_result(
                read_dt,
                rewritten,
                storage_options=resolved_opts,
                max_retries=1,
                attempt_id=attempt_id,
                custom_metadata=custom_metadata,
                _reconciled_outcome_out=outcome_box,
            )
            return MergeCommitResult(
                version=version,
                touched=touched_out,
                rewritten=rewritten,
                committed=committed,
                commit_attempts=attempt,
            )
        except Exception as exc:
            outcome = outcome_box[-1] if outcome_box else "unknown"
            if outcome == "aborted":
                _cleanup_staged_files(table_uri, rewritten.output_relative_paths)
            if outcome != "aborted" or not _is_commit_conflict(exc):
                raise
            last_err = exc
            if attempt >= max_retries:
                break
            time.sleep(initial_backoff_sec * (2 ** (attempt - 1)))

    assert last_err is not None and touched_out is not None and rewritten is not None
    raise last_err


def merge_into_dataframe(
    source_df: object,
    table: DeltaTable | str,
    merge_keys: Sequence[str] | None = None,
    *,
    plan: object | None = None,
    storage_options: dict[str, str] | None = None,
    io_config: object | None = None,
    when_matched: Literal["update", "delete"] = "update",
    when_not_matched: Literal["insert", "ignore"] = "insert",
    allow_multiple_matches: bool | None = None,
    max_retries: int = 3,
    initial_backoff_sec: float = 0.05,
    custom_metadata: dict[str, Any] | None = None,
) -> MergeCommitResult:
    """Execute distributed Delta MERGE on Daft with atomic snapshot-bound commit."""
    _validate_custom_metadata(custom_metadata)
    from daft.functions import monotonically_increasing_id
    from daft.io.delta_lake.merge_constants import SOURCE_ROW_ID_COLUMN, assert_no_reserved_merge_columns
    from daft.io.delta_lake.merge_plan import (
        MergePlan,
        _validate_assignment_target_columns,
        referenced_source_columns,
        resolve_merge_plan,
    )
    from daft.io.delta_lake.merge_rewrite_daft import _validate_all_clause_source_columns, plan_merge_rewrite_daft

    if plan is None:
        plan = resolve_merge_plan(
            merge_keys=merge_keys,
            when_matched=when_matched,
            when_not_matched=when_not_matched,
            allow_multiple_matches=allow_multiple_matches,
        )
    elif not isinstance(plan, MergePlan):
        raise TypeError(f"plan must be a MergePlan, got {type(plan)}")

    can_remove = any(
        c.kind in ("matched_update", "matched_delete", "not_matched_by_source_update", "not_matched_by_source_delete")
        for c in plan.clauses
    )
    if can_remove:
        require_remove_action_support()

    table_uri, resolved_opts = _resolve_table_uri_and_options(table, storage_options)

    # Validate table and prune unused source columns BEFORE materializing source.
    initial_dt = DeltaTable(table_uri, storage_options=resolved_opts)
    target_cols = [f.name for f in initial_dt.schema().fields]
    src_cols = list(source_df.column_names)  # type: ignore[attr-defined]
    assert_table_supported_for_merge(initial_dt, merge_schema=plan.merge_schema, source_columns=src_cols)
    assert_no_reserved_merge_columns(target_cols, side="target")
    assert_no_reserved_merge_columns(src_cols, side="source")
    _validate_all_clause_source_columns(plan, src_cols, target_cols)
    _validate_assignment_target_columns(plan.clauses, target_cols)

    ref_cols = referenced_source_columns(plan, src_cols, target_cols)
    source_materialized = (
        source_df.select(*ref_cols)  # type: ignore[attr-defined]
        .with_column(SOURCE_ROW_ID_COLUMN, monotonically_increasing_id())
        .collect()
    )

    last_err: Exception | None = None
    touched_out: TouchedFilesResult | None = None
    rewritten: RewriteResult | None = None

    for attempt in range(1, max_retries + 1):
        read_dt = initial_dt if attempt == 1 else DeltaTable(table_uri, storage_options=resolved_opts)
        if attempt > 1:
            assert_table_supported_for_merge(
                read_dt,
                merge_schema=plan.merge_schema,
                source_columns=src_cols,
            )

        touched_out, rewritten = plan_merge_rewrite_daft(
            source_materialized,
            read_dt,
            merge_keys=list(plan.merge_keys),
            plan=plan,
            storage_options=resolved_opts,
            io_config=io_config,  # type: ignore[arg-type]
        )
        attempt_id = str(uuid.uuid4())
        outcome_box: list[Literal["committed", "aborted", "unknown"]] = []
        try:
            version, _, committed = commit_rewrite_result(
                read_dt,
                rewritten,
                storage_options=resolved_opts,
                io_config=io_config,
                max_retries=1,
                attempt_id=attempt_id,
                custom_metadata=custom_metadata,
                _reconciled_outcome_out=outcome_box,
            )
            return MergeCommitResult(
                version=version,
                touched=touched_out,
                rewritten=rewritten,
                committed=committed,
                commit_attempts=attempt,
            )
        except Exception as exc:
            outcome = outcome_box[-1] if outcome_box else "unknown"
            if outcome == "aborted":
                _cleanup_staged_files(table_uri, rewritten.output_relative_paths, io_config=io_config)
            if outcome != "aborted" or not _is_commit_conflict(exc):
                raise
            last_err = exc
            if attempt >= max_retries:
                break
            time.sleep(initial_backoff_sec * (2 ** (attempt - 1)))

    assert last_err is not None and touched_out is not None and rewritten is not None
    raise last_err


__all__ = [
    "DeltaMergeCommitUnsupportedError",
    "DeltaMergeSnapshotChangedError",
    "MergeCommitResult",
    "assert_remove_paths_roundtrip",
    "build_remove_actions",
    "commit_rewrite_result",
    "merge_into",
    "merge_into_dataframe",
    "require_remove_action_support",
]
