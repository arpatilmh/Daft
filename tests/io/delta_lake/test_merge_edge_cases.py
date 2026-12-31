"""Edge-case and integration tests for Delta Lake MERGE.

Covers predicate filtering, remove-only deletes, SQL 3-valued logic,
concurrent snapshot commits, retry orphan cleanup, partitioned tables,
table feature guards, selective NOT MATCHED BY SOURCE rewrites,
nondeterministic sources, and S3 (Moto) end-to-end execution.
"""

from __future__ import annotations

import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("deltalake")

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import CommitFailedError
from packaging.version import parse as parse_version

import daft
from daft.daft import IOConfig, S3Config
from daft.io.delta_lake.merge_commit import (
    commit_rewrite_result,
    merge_into,
    merge_into_dataframe,
)
from daft.io.delta_lake.merge_plan import (
    MatchedDelete,
    MatchedUpdate,
    NotMatchedBySourceDelete,
    NotMatchedInsert,
    resolve_merge_plan,
    split_merge_predicate,
)
from daft.io.delta_lake.merge_rewrite_daft import plan_merge_rewrite_daft
from daft.io.delta_lake.merge_table_guard import (
    DeltaMergeUnsupportedTableError,
    assert_table_supported_for_merge,
)
from daft.io.delta_lake.merge_touched_files import DeltaMergeMultipleMatchesError

requires_remove = pytest.mark.skipif(
    parse_version(__import__("deltalake").__version__) < parse_version("1.6.4"),
    reason="deltalake>=1.6.4 required for RemoveAction commits",
)


def test_split_merge_predicate_rejects_top_level_or() -> None:
    with pytest.raises(ValueError, match="top-level OR"):
        split_merge_predicate("target.id = source.id OR target.sk = source.sk")


@requires_remove
def test_on_filter_preserves_unrelated_rows_with_same_key(tmp_path: Path) -> None:
    """``ON target.id = source.id AND target.day = 'a'`` must keep day='b'."""
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1, 1], "day": ["a", "b"], "val": ["x", "y"]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "val": ["Z"]})
    summary = source.write_deltalake(
        str(table_path),
        mode="merge",
        merge_predicate="target.id = source.id AND target.day = 'a'",
        when_matched_update={"val": "source.val"},
        when_not_matched="ignore",
    ).to_pydict()

    assert summary["committed"] == [True]
    assert summary["num_updated"] == [1]
    assert summary["num_copied"] == [1]

    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    by_day = {r["day"]: r["val"] for r in rows}
    assert by_day == {"a": "Z", "b": "y"}


@requires_remove
def test_conditional_matched_update_keeps_other_rows_with_same_key(tmp_path: Path) -> None:
    """Clause hits must be keyed by target row id, not business keys only."""
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1, 1], "tag": ["x", "y"], "val": ["old_x", "old_y"]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "tag": ["x"], "val": ["new_x"]})
    plan = resolve_merge_plan(
        merge_keys=["id"],
        when_matched_update="all",
        when_matched_update_condition="target.tag = 'x'",
        when_not_matched="ignore",
    )
    committed = merge_into_dataframe(source, str(table_path), plan=plan)
    assert committed.committed is True
    assert committed.rewritten.num_updated == 1
    assert committed.rewritten.num_copied == 1
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    vals = {r["tag"]: r["val"] for r in rows}
    assert vals == {"x": "new_x", "y": "old_y"}


@requires_remove
def test_remove_only_delete_commits_empty_table(tmp_path: Path) -> None:
    """Deleting the only row in a file must commit a remove-only transaction."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["only"]}), mode="overwrite")
    version_before = DeltaTable(str(table_path)).version()

    source = daft.from_pydict({"id": [1], "val": ["only"]})
    summary = source.write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        when_matched="delete",
        when_not_matched="ignore",
    ).to_pydict()

    assert summary["committed"] == [True]
    assert summary["num_deleted"] == [1]
    assert summary["version"] == [version_before + 1]
    assert DeltaTable(str(table_path)).to_pyarrow_table().num_rows == 0


@requires_remove
def test_delete_condition_treats_sql_null_as_clause_miss(tmp_path: Path) -> None:
    """``WHEN MATCHED AND target.v = 'delete' THEN DELETE`` must keep v=NULL."""
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1, 2, 3], "v": ["delete", None, "keep"]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1, 2, 3], "v": ["x", "y", "z"]})
    summary = source.write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        merge_clauses=[MatchedDelete(condition="target.v = 'delete'")],
    ).to_pydict()

    assert summary["committed"] == [True]
    assert summary["num_deleted"] == [1]
    assert summary["num_copied"] == [2]
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    by_id = {r["id"]: r["v"] for r in rows}
    assert by_id == {2: None, 3: "keep"}


@requires_remove
def test_interleaved_insert_only_merges_cannot_duplicate(tmp_path: Path) -> None:
    """Two staged insert-only merges from version 0: second MUST fail atomically."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    snap0_a = DeltaTable(str(table_path))
    snap0_b = DeltaTable(str(table_path))
    assert snap0_a.version() == 0 and snap0_b.version() == 0

    src = daft.from_pydict({"id": [99], "val": ["NEW"]})
    plan = resolve_merge_plan(merge_keys=["id"])

    _, rw_a = plan_merge_rewrite_daft(src, snap0_a, plan=plan)
    _, rw_b = plan_merge_rewrite_daft(src, snap0_b, plan=plan)

    v_a, _, committed_a = commit_rewrite_result(snap0_a, rw_a)
    assert committed_a is True and v_a == 1

    with pytest.raises(CommitFailedError):
        commit_rewrite_result(snap0_b, rw_b)

    final = DeltaTable(str(table_path)).to_pyarrow_table()
    assert final.num_rows == 2
    assert final.column("id").to_pylist().count(99) == 1


@requires_remove
def test_retry_reloads_fresh_snapshot_and_cleans_orphans(tmp_path: Path) -> None:
    """Passing a stale DeltaTable handle into write_deltalake still commits cleanly."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    stale_dt = DeltaTable(str(table_path))
    assert stale_dt.version() == 0

    # Competing write advances table to version 1.
    write_deltalake(str(table_path), pa.table({"id": [2], "val": ["b"]}), mode="append")
    assert DeltaTable(str(table_path)).version() == 1

    source = daft.from_pydict({"id": [2, 3], "val": ["B", "c"]})
    summary = source.write_deltalake(stale_dt, mode="merge", merge_keys=["id"]).to_pydict()
    assert summary["committed"] == [True]
    assert summary["version"] == [2]

    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {r["id"]: r["val"] for r in rows} == {1: "a", 2: "B", 3: "c"}


@requires_remove
def test_partitioned_table_insert_and_partition_merge_key(tmp_path: Path) -> None:
    """Partitioned MERGE sets AddFile partition values and supports partition merge keys."""
    table_path = tmp_path / "part_t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1, 2], "p": [1, 1], "val": ["a", "b"]}),
        mode="overwrite",
        partition_by=["p"],
    )

    # 1. Insert into new partition p=2 + update id=2 in p=1 (copying id=1 in same file).
    source = daft.from_pydict({"id": [2, 3], "p": [1, 2], "val": ["B", "c"]})
    summary = source.write_deltalake(str(table_path), mode="merge", merge_keys=["id"]).to_pydict()
    assert summary["committed"] == [True]
    assert summary["num_updated"] == [1]
    assert summary["num_copied"] == [1]
    assert summary["num_inserted"] == [1]

    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {(r["id"], r["p"]): r["val"] for r in rows} == {(1, 1): "a", (2, 1): "B", (3, 2): "c"}

    # 2. Merge using the partition column ``p`` itself as a merge key!
    src2 = daft.from_pydict({"id": [3], "p": [2], "val": ["C2"]})
    summary2 = src2.write_deltalake(str(table_path), mode="merge", merge_keys=["p", "id"]).to_pydict()
    assert summary2["committed"] == [True]
    assert summary2["num_files_rewritten"] == [1]
    rows2 = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {(r["id"], r["p"]): r["val"] for r in rows2} == {(1, 1): "a", (2, 1): "B", (3, 2): "C2"}


@requires_remove
def test_check_constraint_and_append_only_rejected(tmp_path: Path) -> None:
    """Tables with Delta CHECK constraints or appendOnly=true fail fast before write."""
    constrained = tmp_path / "chk"
    write_deltalake(
        str(constrained),
        pa.table({"id": [1], "v": [5]}),
        mode="overwrite",
    )
    DeltaTable(str(constrained)).alter.add_constraint({"positive_v": "v >= 0"})
    with pytest.raises(DeltaMergeUnsupportedTableError, match="CHECK constraints"):
        daft.from_pydict({"id": [1], "v": [-1]}).write_deltalake(str(constrained), mode="merge", merge_keys=["id"])
    assert DeltaTable(str(constrained)).to_pyarrow_table().to_pylist() == [{"id": 1, "v": 5}]

    append_only = tmp_path / "ao"
    write_deltalake(
        str(append_only),
        pa.table({"id": [1], "v": [5]}),
        mode="overwrite",
        configuration={"delta.appendOnly": "true"},
    )
    with pytest.raises(DeltaMergeUnsupportedTableError, match="append-only"):
        daft.from_pydict({"id": [1], "v": [6]}).write_deltalake(str(append_only), mode="merge", merge_keys=["id"])


@requires_remove
def test_selective_nmbs_only_rewrites_qualifying_files(tmp_path: Path) -> None:
    """A selective NMBS delete must rewrite ONLY the file containing qualifying rows."""
    table_path = tmp_path / "nmbs3"
    write_deltalake(str(table_path), pa.table({"id": [1], "expired": [False]}), mode="overwrite")
    write_deltalake(str(table_path), pa.table({"id": [2], "expired": [True]}), mode="append")
    write_deltalake(str(table_path), pa.table({"id": [3], "expired": [False]}), mode="append")
    dt0 = DeltaTable(str(table_path))
    assert len(pa.table(dt0.get_add_actions())) == 3

    # Case A: zero qualifying rows -> 0 files touched, no-op.
    source_noop = daft.from_pydict({"id": [2], "expired": [True]})
    summary_noop = source_noop.write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        merge_clauses=[NotMatchedBySourceDelete(condition="target.expired = true")],
    ).to_pydict()
    assert summary_noop["committed"] == [False]
    assert summary_noop["num_files_rewritten"] == [0]

    # Case B: only file 2 has expired=True -> ONLY 1 of 3 files is touched & removed!
    source_one = daft.from_pydict({"id": [999], "expired": [False]})
    summary_one = source_one.write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        merge_clauses=[NotMatchedBySourceDelete(condition="target.expired = true")],
    ).to_pydict()
    assert summary_one["committed"] == [True]
    assert summary_one["num_deleted"] == [1]
    assert summary_one["num_files_rewritten"] == [1]
    remaining_ids = sorted(r["id"] for r in DeltaTable(str(table_path)).to_pyarrow_table().to_pylist())
    assert remaining_ids == [1, 3]


@requires_remove
def test_nondeterministic_source_two_insert_clauses_exact_count(tmp_path: Path) -> None:
    """Nondeterministic source across two ordered insert clauses must not lose/duplicate rows."""
    table_path = tmp_path / "rand_src"
    write_deltalake(
        str(table_path),
        pa.table({"id": [-1], "bucket": ["init"]}),
        mode="overwrite",
    )

    @daft.func
    def rand_flag(x: int) -> float:
        return random.random()

    n_rows = 1000
    source = daft.from_pydict({"id": list(range(n_rows))}).with_column("r", rand_flag(daft.col("id")))
    summary = source.write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        merge_clauses=[
            MatchedUpdate(set={"bucket": "'upd'"}),
            NotMatchedInsert(values={"id": "source.id", "bucket": "'low'"}, condition="source.r < 0.5"),
            NotMatchedInsert(values={"id": "source.id", "bucket": "'high'"}),
        ],
    ).to_pydict()

    assert summary["committed"] == [True]
    assert summary["num_inserted"] == [n_rows]

    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    inserted_ids = [r["id"] for r in rows if r["id"] >= 0]
    assert len(inserted_ids) == n_rows
    assert len(set(inserted_ids)) == n_rows


def _start_moto_subprocess() -> tuple[subprocess.Popen[bytes], str]:
    """Start moto.server in a separate process to avoid GIL deadlocks with Rust HTTP clients."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    endpoint = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "moto.server", "-H", "127.0.0.1", "-p", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{endpoint}/moto-api/", timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, endpoint
        except (OSError, ValueError):
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("moto.server did not start within 10s")


@requires_remove
def test_s3_moto_end_to_end_merge() -> None:
    """End-to-end S3 MERGE (partitioned) commits cleanly without post-upload failures."""
    boto3 = pytest.importorskip("boto3")
    pytest.importorskip("moto.server")

    proc, endpoint = _start_moto_subprocess()
    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-east-1",
        )
        bucket = "daft-merge-e2e"
        s3.create_bucket(Bucket=bucket)
        table_uri = f"s3://{bucket}/tbl"

        storage_opts = {
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_REGION": "us-east-1",
            "AWS_ENDPOINT_URL": endpoint,
            "AWS_ALLOW_HTTP": "true",
            "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
        }
        write_deltalake(
            table_uri,
            pa.table({"id": [1, 2], "p": [10, 20], "val": ["a", "b"]}),
            mode="overwrite",
            partition_by=["p"],
            storage_options=storage_opts,
        )

        io_config = IOConfig(
            s3=S3Config(
                endpoint_url=endpoint,
                key_id="testing",
                access_key="testing",
                region_name="us-east-1",
                use_ssl=False,
            )
        )
        source = daft.from_pydict({"id": [2, 3], "p": [20, 30], "val": ["B", "c"]})
        summary = source.write_deltalake(
            table_uri,
            mode="merge",
            merge_keys=["id"],
            io_config=io_config,
            allow_unsafe_rename=True,
        ).to_pydict()

        assert summary["committed"] == [True]
        assert summary["num_updated"] == [1]
        assert summary["num_inserted"] == [1]
        assert summary["num_files_rewritten"] == [1]

        dt = DeltaTable(table_uri, storage_options=storage_opts)
        assert dt.version() == 1
        rows = dt.to_pyarrow_table().to_pylist()
        assert {(r["id"], r["p"]): r["val"] for r in rows} == {(1, 10): "a", (2, 20): "B", (3, 30): "c"}

        # Escaped partition values on S3 must remove old files cleanly without double-encoding.
        escaped_uri = f"s3://{bucket}/tbl_escaped"
        write_deltalake(
            escaped_uri,
            pa.table({"id": [1, 2], "part": ["x y", "100%done"], "val": [1, 1]}),
            mode="overwrite",
            partition_by=["part"],
            storage_options=storage_opts,
        )
        esc_src = daft.from_pydict({"id": [1, 2], "val": [2, 2]})
        esc_summary = (
            esc_src.merge_into_deltalake(escaped_uri, io_config=io_config, allow_unsafe_rename=True)
            .on("target.id = source.id")
            .when_matched_update(set={"val": "source.val"})
            .execute()
            .to_pydict()
        )
        assert esc_summary["committed"] == [True]
        dt_esc = DeltaTable(escaped_uri, storage_options=storage_opts)
        assert len(dt_esc.file_uris()) == 2
        esc_rows = sorted(dt_esc.to_pyarrow_table().to_pylist(), key=lambda r: r["id"])
        assert [(r["id"], r["part"], r["val"]) for r in esc_rows] == [(1, "x y", 2), (2, "100%done", 2)]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@requires_remove
def test_repeat_insert_same_key_does_not_duplicate(tmp_path: Path) -> None:
    """Second MERGE for an existing key must upsert, not blind-append a duplicate row."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    merge_into(
        pa.table({"id": [99], "val": ["v1"]}),
        str(table_path),
        merge_keys=["id"],
        when_not_matched="insert",
    )
    merge_into(
        pa.table({"id": [99], "val": ["v2"]}),
        str(table_path),
        merge_keys=["id"],
        when_not_matched="insert",
    )
    final = DeltaTable(str(table_path)).to_pyarrow_table()
    assert final.num_rows == 2
    assert final.column("id").to_pylist().count(99) == 1
    by_id = dict(zip(final.column("id").to_pylist(), final.column("val").to_pylist()))
    assert by_id[99] == "v2"


@requires_remove
def test_multi_match_delete_only_deduplicates_target_rows(tmp_path: Path) -> None:
    """Multi-match delete-only merges must delete once and never duplicate surviving target rows."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1, 2], "val": ["a", "b"]}), mode="overwrite")

    # id=1 has two source pairs (one hits delete, one misses); id=2 has two pairs (both miss -> copy ONCE).
    source = daft.from_pydict({"id": [1, 1, 2, 2], "flag": [1, 0, 0, 0]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_delete(condition="source.flag = 1")
        .allow_multiple_matches(True)
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["num_deleted"] == [1]

    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert rows == [{"id": 2, "val": "b"}]


@requires_remove
def test_non_nullable_target_column_rejects_null_write(tmp_path: Path) -> None:
    """MERGE must reject NULL values targeting a non-nullable Delta column."""
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64(), nullable=False), pa.field("val", pa.string(), nullable=False)])
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["ok"]}, schema=schema), mode="overwrite")

    source = daft.from_pydict({"id": [2], "val": [None]})
    with pytest.raises(ValueError, match="non-nullable"):
        source.write_deltalake(str(table_path), mode="merge", merge_keys=["id"])


@requires_remove
def test_conditional_update_zero_hits_with_insert_skips_file_rewrite(tmp_path: Path) -> None:
    """When matched rows hit 0 updates/deletes and only inserts occur, target files are NOT rewritten."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "ver": [10]}), mode="overwrite")
    before_files = set(DeltaTable(str(table_path)).file_uris())

    source = daft.from_pydict({"id": [1, 2], "ver": [5, 1]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(condition="source.ver > target.ver", updates={"ver": "source.ver"})
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["num_updated"] == [0]
    assert summary["num_inserted"] == [1]
    assert summary["num_files_rewritten"] == [0]

    after_files = set(DeltaTable(str(table_path)).file_uris())
    assert before_files.issubset(after_files), "original target file should remain untouched"
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {r["id"]: r["ver"] for r in rows} == {1: 10, 2: 1}


def test_merge_plan_rejects_nondeterministic_on_predicate() -> None:
    with pytest.raises(ValueError, match="Nondeterministic"):
        resolve_merge_plan(
            merge_predicate="target.id = source.id AND rand() > 0.5",
            merge_clauses=[MatchedUpdate(set={"val": "source.val"})],
        )


@requires_remove
def test_update_all_rejects_missing_source_columns(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "val": ["a"], "extra": ["x"]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "val": ["b"]})
    with pytest.raises(ValueError, match="UPDATE ALL"):
        source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()


@requires_remove
def test_conditional_delete_multi_match_raises_without_opt_in(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    source = daft.from_pydict({"id": [1, 1], "flag": [1, 0]})
    with pytest.raises(DeltaMergeMultipleMatchesError, match="unconditional"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_delete(condition="source.flag = 1")
            .execute()
        )


@requires_remove
def test_numeric_update_cast_overflow_raises(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("tiny", pa.int8())])
    write_deltalake(str(table_path), pa.table({"id": [1], "tiny": [1]}, schema=schema), mode="overwrite")
    source = daft.from_pydict({"id": [1], "tiny": [200]})
    with pytest.raises(ValueError, match="cast failed"):
        source.write_deltalake(
            str(table_path),
            mode="merge",
            merge_keys=["id"],
            when_matched_update={"tiny": "source.tiny"},
        )


@requires_remove
def test_nested_struct_not_null_rejects_null_inner(tmp_path: Path) -> None:
    struct_type = pa.struct([pa.field("inner", pa.string(), nullable=False)])
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("s", struct_type)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "s": [{"inner": "ok"}]}, schema=schema),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "s": [{"inner": None}]})
    with pytest.raises(ValueError, match="non-nullable"):
        source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()


def test_field_invariant_metadata_blocks_merge() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    leaf_type = SimpleNamespace()
    amount_field = SimpleNamespace(
        name="amount",
        type=leaf_type,
        metadata={"delta.invariants.min": "0"},
    )
    schema = SimpleNamespace(fields=[amount_field])

    table = MagicMock()
    table.metadata.return_value = MagicMock(configuration={})
    table.protocol.return_value = MagicMock(reader_features=(), writer_features=())
    table.schema.return_value = schema
    table.get_add_actions.return_value = pa.table({"path": pa.array([], type=pa.string())})

    with pytest.raises(DeltaMergeUnsupportedTableError, match="invariants"):
        assert_table_supported_for_merge(table)


def test_merge_plan_rejects_random_int_in_on_predicate() -> None:
    with pytest.raises(ValueError, match="random_int"):
        resolve_merge_plan(
            merge_predicate="target.id = source.id AND random_int() = 1",
            merge_clauses=[MatchedUpdate(set={"val": "source.val"})],
        )


@requires_remove
def test_reserved_target_row_id_column_rejected(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "_daft_delta_target_row_id": [100], "v": [1]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "v": [2]})
    with pytest.raises(ValueError, match="reserved"):
        source.write_deltalake(str(table_path), mode="merge", merge_keys=["id"])


@requires_remove
def test_misspelled_update_column_raises(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    source = daft.from_pydict({"id": [1], "val": ["b"]})
    with pytest.raises(ValueError, match="not in the target schema"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"vall": "source.val"})
            .execute()
        )


@requires_remove
def test_allow_multiple_matches_on_update_raises(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    source = daft.from_pydict({"id": [1, 1], "val": ["b", "c"]})
    with pytest.raises(ValueError, match="WHEN MATCHED clauses are DELETE"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update_all()
            .allow_multiple_matches(True)
            .execute()
        )


@requires_remove
def test_nested_struct_int8_overflow_raises(tmp_path: Path) -> None:
    struct_type = pa.struct([pa.field("n", pa.int8())])
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("s", struct_type)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "s": [{"n": 1}]}, schema=schema),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1], "s": [{"n": 128}]})
    with pytest.raises(ValueError, match="cast failed"):
        source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()


@requires_remove
def test_delta_map_field_type_converts_for_validation(tmp_path: Path) -> None:
    """Deltalake 1.6+ map types (arro3) must convert for nested nullability checks."""
    from daft.io.delta_lake.merge_rewrite_daft import _delta_type_to_daft

    map_type = pa.map_(pa.string(), pa.int64())
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("m", map_type)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "m": [[("k", 10)]]}, schema=schema),
        mode="overwrite",
    )
    map_field_type = DeltaTable(str(table_path)).schema().fields[1].type
    daft_type = _delta_type_to_daft(map_field_type)
    assert daft_type.is_map()


@requires_remove
def test_insert_only_skips_existing_keys(tmp_path: Path) -> None:
    """Insert-only MERGE must not append rows whose keys already exist in the target."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    source = daft.from_pydict({"id": [1, 2], "val": ["x", "b"]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["num_inserted"] == [1]
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert sorted(r["id"] for r in rows) == [1, 2]
    assert sum(1 for r in rows if r["id"] == 1) == 1


def test_merge_plan_rejects_uuidv7_in_on_predicate() -> None:
    with pytest.raises(ValueError, match="uuidv7"):
        resolve_merge_plan(
            merge_predicate="target.id = source.id AND uuidv7() = source.sk",
            merge_clauses=[MatchedUpdate(set={"val": "source.val"})],
        )


@requires_remove
def test_list_int8_overflow_raises(tmp_path: Path) -> None:
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("arr", pa.list_(pa.int8()))])
    write_deltalake(str(table_path), pa.table({"id": [1], "arr": [[1]]}, schema=schema), mode="overwrite")
    src_schema = pa.schema([pa.field("id", pa.int64()), pa.field("arr", pa.list_(pa.int64()))])
    source = daft.from_arrow(pa.table({"id": [1], "arr": [[128]]}, schema=src_schema))
    with pytest.raises(ValueError, match="cast failed"):
        source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()


@requires_remove
def test_assign_null_to_nullable_struct_succeeds(tmp_path: Path) -> None:
    struct_type = pa.struct([pa.field("n", pa.int64(), nullable=True)])
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("s", struct_type, nullable=True)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "s": [{"n": 1}]}, schema=schema),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"s": "NULL"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    row = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()[0]
    assert row["s"] is None


def test_merge_plan_rejects_uuid_v7_alias_and_current_date_keyword() -> None:
    """Registered nondeterministic aliases and bare SQL keywords must be rejected."""
    with pytest.raises(ValueError, match="Nondeterministic"):
        resolve_merge_plan(
            merge_predicate="target.id = source.id AND hash(uuid_v7()) % 2 = 0",
            merge_clauses=[MatchedUpdate(set={"val": "source.val"})],
        )
    with pytest.raises(ValueError, match="Nondeterministic"):
        resolve_merge_plan(
            merge_predicate="target.id = source.id AND target.dt = CURRENT_DATE",
            merge_clauses=[MatchedUpdate(set={"val": "source.val"})],
        )


@requires_remove
def test_valid_same_type_and_narrowing_array_updates_succeed(tmp_path: Path) -> None:
    """Valid same-type and narrowing array<tinyint> updates (including NULL elements) must succeed."""
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("arr", pa.list_(pa.int8()))])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1, 2], "arr": [[1], [3]]}, schema=schema),
        mode="overwrite",
    )

    # Exact same type (array<tinyint> -> array<tinyint>)
    same_src = daft.from_arrow(pa.table({"id": [1], "arr": [[2]]}, schema=schema))
    s1 = same_src.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()
    assert s1.to_pydict()["committed"] == [True]

    # Narrowing with valid values and genuine NULL element (array<int64> -> array<tinyint>)
    wide_schema = pa.schema([pa.field("id", pa.int64()), pa.field("arr", pa.list_(pa.int64()))])
    wide_src = daft.from_arrow(pa.table({"id": [2], "arr": [[10, None]]}, schema=wide_schema))
    s2 = (
        wide_src.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"arr": "source.arr"})
        .execute()
    )
    assert s2.to_pydict()["committed"] == [True]

    rows = {r["id"]: r["arr"] for r in DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()}
    assert rows == {1: [2], 2: [10, None]}


@requires_remove
def test_explicit_set_and_two_level_struct_int8_overflow_raises(tmp_path: Path) -> None:
    """Explicit SET struct assignments and nested multi-level struct overflows must fail."""
    inner_type = pa.struct([pa.field("n", pa.int8())])
    outer_type = pa.struct([pa.field("inner", inner_type)])
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("s", outer_type)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "s": [{"inner": {"n": 1}}]}, schema=schema),
        mode="overwrite",
    )

    source = daft.from_pydict({"id": [1], "s": [{"inner": {"n": 128}}]})
    with pytest.raises(ValueError, match="cast failed"):
        source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update_all().execute()

    with pytest.raises(ValueError, match="cast failed"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"s": "source.s"})
            .execute()
        )


@requires_remove
def test_map_update_succeeds_and_map_value_overflow_raises(tmp_path: Path) -> None:
    """Valid map updates succeed E2E while map value overflow fails instead of writing NULL."""
    map_type = pa.map_(pa.string(), pa.int8())
    table_path = tmp_path / "t"
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("m", map_type)])
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "m": [[("k", 10)]]}, schema=schema),
        mode="overwrite",
    )

    ok_src = daft.from_arrow(pa.table({"id": [1], "m": [[("k", 42)]]}, schema=schema))
    summary = (
        ok_src.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"m": "source.m"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    row = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()[0]
    assert dict(row["m"]) == {"k": 42}

    wide_schema = pa.schema([pa.field("id", pa.int64()), pa.field("m", pa.map_(pa.string(), pa.int64()))])
    bad_src = daft.from_arrow(pa.table({"id": [1], "m": [[("k", 128)]]}, schema=wide_schema))
    with pytest.raises(ValueError, match="cast failed"):
        (
            bad_src.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"m": "source.m"})
            .execute()
        )


@requires_remove
def test_insert_only_duplicate_existing_source_keys_matches_spark(tmp_path: Path) -> None:
    """Insert-only MERGE with duplicate existing source keys excludes both and inserts new keys."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    before_files = set(DeltaTable(str(table_path)).file_uris())

    source = daft.from_pydict({"id": [1, 1, 2], "val": ["x", "y", "b"]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["num_inserted"] == [1]
    assert summary["num_files_rewritten"] == [0]

    after_files = set(DeltaTable(str(table_path)).file_uris())
    assert before_files.issubset(after_files)
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {(r["id"], r["val"]) for r in rows} == {(1, "a"), (2, "b")}


@requires_remove
def test_insert_only_duplicate_existing_source_keys_with_on_filter(tmp_path: Path) -> None:
    """Insert-only MERGE with a non-equality ON filter excludes matching duplicates and inserts unmatched."""
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "ver": [5], "val": ["keep"]}),
        mode="overwrite",
    )
    source = daft.from_pydict({"id": [1, 1, 1, 2], "ver": [10, 10, 1, 1], "val": ["x", "y", "older", "new"]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id AND target.ver <= source.ver")
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["num_inserted"] == [2]
    assert summary["num_files_rewritten"] == [0]
    rows = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()
    assert {(r["id"], r["ver"], r["val"]) for r in rows} == {(1, 5, "keep"), (1, 1, "older"), (2, 1, "new")}


@requires_remove
def test_volatile_set_expression_evaluates_once_for_cast_validation(tmp_path: Path) -> None:
    """Volatile SET producing 127 or 128 for nullable int8 must commit 127 or raise, never NULL."""
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("v", pa.int8(), nullable=True)])
    commits = 0
    overflows = 0
    for trial in range(40):
        table_path = tmp_path / f"t_{trial}"
        write_deltalake(str(table_path), pa.table({"id": [1], "v": [1]}, schema=schema), mode="overwrite")
        source = daft.from_pydict({"id": [1]})
        try:
            source.merge_into_deltalake(str(table_path)).on("target.id = source.id").when_matched_update(
                set={"v": "hash(uuidv7()) % 2 + 127"}
            ).execute()
        except ValueError as exc:
            assert "cast failed" in str(exc)
            overflows += 1
        else:
            val = DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()[0]["v"]
            assert val == 127, f"trial {trial} silently committed {val!r} instead of 127 or raising"
            commits += 1
    assert commits + overflows == 40


@requires_remove
def test_empty_array_of_non_nullable_structs_allowed_and_null_element_rejected(tmp_path: Path) -> None:
    """Empty array [] succeeds on array<struct> with non-nullable elements while [None] raises."""
    struct_type = pa.struct([pa.field("x", pa.int64(), nullable=False)])
    arr_type = pa.list_(pa.field("item", struct_type, nullable=False))
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("items", arr_type, nullable=True)])

    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "items": [[{"x": 1}]]}, schema=schema),
        mode="overwrite",
    )

    empty_src = daft.from_arrow(pa.table({"id": [1], "items": [[]]}, schema=schema))
    summary = (
        empty_src.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"items": "source.items"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()[0]["items"] == []

    nullable_arr_schema = pa.schema([pa.field("id", pa.int64()), pa.field("items", pa.list_(struct_type))])
    null_elem_src = daft.from_arrow(pa.table({"id": [1], "items": [[None]]}, schema=nullable_arr_schema))
    with pytest.raises(ValueError, match="non-nullable"):
        (
            null_elem_src.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"items": "source.items"})
            .execute()
        )


@requires_remove
def test_boolean_and_date_partition_remove_actions_use_delta_serialization(tmp_path: Path) -> None:
    """RemoveFile partitionValues must serialize booleans lowercase ('true'/'false') per Delta protocol."""
    import datetime
    import json

    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table(
            {
                "id": [1, 2],
                "flag": [True, False],
                "dt": [datetime.date(2026, 12, 31), datetime.date(2026, 1, 1)],
                "val": ["a", "b"],
            }
        ),
        mode="overwrite",
        partition_by=["flag", "dt"],
    )

    source = daft.from_pydict({"id": [1], "val": ["A"]})
    summary = (
        source.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"val": "source.val"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]

    log_path = table_path / "_delta_log" / "00000000000000000001.json"
    entries = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    removes = [e["remove"] for e in entries if "remove" in e]
    adds = [e["add"] for e in entries if "add" in e]
    assert len(removes) == 1
    assert len(adds) == 1
    assert removes[0]["partitionValues"] == {"flag": "true", "dt": "2026-12-31"}
    assert removes[0]["partitionValues"] == adds[0]["partitionValues"]


@requires_remove
def test_escaped_partition_paths_remove_action_not_double_encoded(tmp_path: Path) -> None:
    """Escaped partition paths must match AddFile paths byte-for-byte in RemoveFile actions."""
    import json

    parts = ["x y", "a/b", "100%done", "a+b", "tag#1", "café"]
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": list(range(len(parts))), "part": parts, "v": [1] * len(parts)}),
        mode="overwrite",
        partition_by=["part"],
    )

    def _read_log(version: int) -> list[dict[str, object]]:
        log_file = table_path / "_delta_log" / f"{version:020d}.json"
        return [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]

    v0_adds = {e["add"]["partitionValues"]["part"]: e["add"]["path"] for e in _read_log(0) if "add" in e}

    # Merge 1 replaces delta-rs written files.
    src1 = daft.from_pydict({"id": list(range(len(parts))), "v": [2] * len(parts)})
    s1 = (
        src1.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"v": "source.v"})
        .execute()
        .to_pydict()
    )
    assert s1["committed"] == [True]
    v1_entries = _read_log(1)
    v1_rems = {e["remove"]["partitionValues"]["part"]: e["remove"]["path"] for e in v1_entries if "remove" in e}
    v1_adds = {e["add"]["partitionValues"]["part"]: e["add"]["path"] for e in v1_entries if "add" in e}
    assert v1_rems == v0_adds

    dt1 = DeltaTable(str(table_path))
    assert len(dt1.file_uris()) == len(parts)
    rows1 = sorted(dt1.to_pyarrow_table().to_pylist(), key=lambda r: r["id"])
    assert [(r["id"], r["part"], r["v"]) for r in rows1] == [(i, p, 2) for i, p in enumerate(parts)]

    # Merge 2 replaces Daft-written files.
    src2 = daft.from_pydict({"id": list(range(len(parts))), "v": [3] * len(parts)})
    s2 = (
        src2.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_update(set={"v": "source.v"})
        .execute()
        .to_pydict()
    )
    assert s2["committed"] == [True]
    v2_entries = _read_log(2)
    v2_rems = {e["remove"]["partitionValues"]["part"]: e["remove"]["path"] for e in v2_entries if "remove" in e}
    v2_adds = {e["add"]["partitionValues"]["part"]: e["add"]["path"] for e in v2_entries if "add" in e}
    assert v2_rems == v1_adds

    dt2 = DeltaTable(str(table_path))
    assert len(dt2.file_uris()) == len(parts)
    rows2 = sorted(dt2.to_pyarrow_table().to_pylist(), key=lambda r: r["id"])
    assert [(r["id"], r["part"], r["v"]) for r in rows2] == [(i, p, 3) for i, p in enumerate(parts)]

    # Merge 3 deletes one escaped partition cleanly (remove-only commit).
    src3 = daft.from_pydict({"id": [2]})
    s3 = (
        src3.merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_matched_delete()
        .execute()
        .to_pydict()
    )
    assert s3["committed"] == [True]
    v3_rems = {e["remove"]["partitionValues"]["part"]: e["remove"]["path"] for e in _read_log(3) if "remove" in e}
    assert v3_rems == {"100%done": v2_adds["100%done"]}

    dt3 = DeltaTable(str(table_path))
    assert len(dt3.file_uris()) == len(parts) - 1
    remaining_ids = sorted(r["id"] for r in dt3.to_pyarrow_table().to_pylist())
    assert remaining_ids == [0, 1, 3, 4, 5]


@requires_remove
def test_binary_partition_column_rejected_before_upload(tmp_path: Path) -> None:
    """MERGE rejects binary-partitioned Delta tables up front without staging any files."""
    table_path = tmp_path / "t"
    write_deltalake(
        str(table_path),
        pa.table({"id": [1], "bp": pa.array([b"\x00\x01a"], type=pa.binary()), "v": [10]}),
        mode="overwrite",
        partition_by=["bp"],
    )
    before_files = set(table_path.rglob("*.parquet"))

    source = daft.from_pydict({"id": [1], "v": [20]})
    with pytest.raises(DeltaMergeUnsupportedTableError, match="binary partition"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"v": "source.v"})
            .execute()
        )

    assert DeltaTable(str(table_path)).version() == 0
    assert set(table_path.rglob("*.parquet")) == before_files


def test_serialize_delta_partition_value_binary_escape() -> None:
    r"""Binary partition values serialize using Delta protocol \u00XX byte escapes."""
    from daft.io.delta_lake.merge_commit import _serialize_delta_partition_value

    assert _serialize_delta_partition_value(b"\x00\x01a") == "\\u0000\\u0001\\u0061"


@requires_remove
@pytest.mark.parametrize(
    ("log_path", "disk_name"),
    [
        ("%41.parquet", "A.parquet"),
        ("with%2Bplus.parquet", "with+plus.parquet"),
        ("caf%c3%a9.parquet", "café.parquet"),
    ],
)
def test_alternate_uri_encoded_add_path_rejected_before_staging(
    tmp_path: Path,
    log_path: str,
    disk_name: str,
) -> None:
    """Alternate URI spellings that delta-rs RemoveAction cannot round-trip fail before staging."""
    import json

    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "v": [10]}), mode="overwrite")
    orig_pq = next(table_path.glob("*.parquet"))
    orig_pq.rename(table_path / disk_name)

    log0 = table_path / "_delta_log" / "00000000000000000000.json"
    rewritten_lines = []
    for line in log0.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if "add" in entry:
            entry["add"]["path"] = log_path
        rewritten_lines.append(json.dumps(entry))
    log0.write_text("\n".join(rewritten_lines) + "\n")

    assert DeltaTable(str(table_path)).to_pyarrow_table().to_pylist() == [{"id": 1, "v": 10}]
    before_files = set(table_path.rglob("*.parquet"))

    source = daft.from_pydict({"id": [1], "v": [20]})
    with pytest.raises(DeltaMergeUnsupportedTableError, match="alternate URI encoding"):
        (
            source.merge_into_deltalake(str(table_path))
            .on("target.id = source.id")
            .when_matched_update(set={"v": "source.v"})
            .execute()
        )

    assert DeltaTable(str(table_path)).version() == 0
    assert set(table_path.rglob("*.parquet")) == before_files


@requires_remove
def test_conflict_reconciles_once_per_attempt_via_commit_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single commit conflict reconciles once via commit JSON without full history scans."""
    import daft.io.delta_lake.merge_commit as merge_commit_mod

    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1, 2], "val": ["a", "b"]}), mode="overwrite")

    orig_create = DeltaTable.create_write_transaction
    orig_reconcile = merge_commit_mod._reconcile_commit_outcome
    orig_history = DeltaTable.history
    conflict_injected = {"done": False}
    reconcile_calls = {"count": 0}
    history_calls = {"count": 0}

    def _inject_conflict_once(self: DeltaTable, *args: object, **kwargs: object) -> object:
        if not conflict_injected["done"]:
            conflict_injected["done"] = True
            write_deltalake(str(table_path), pa.table({"id": [3], "val": ["c"]}), mode="append")
        return orig_create(self, *args, **kwargs)

    def _spy_reconcile(*args: object, **kwargs: object) -> str:
        reconcile_calls["count"] += 1
        return orig_reconcile(*args, **kwargs)

    def _spy_history(self: DeltaTable, *args: object, **kwargs: object) -> object:
        history_calls["count"] += 1
        return orig_history(self, *args, **kwargs)

    monkeypatch.setattr(DeltaTable, "create_write_transaction", _inject_conflict_once)
    monkeypatch.setattr(merge_commit_mod, "_reconcile_commit_outcome", _spy_reconcile)
    monkeypatch.setattr(DeltaTable, "history", _spy_history)

    summary = (
        daft.from_pydict({"id": [1], "val": ["A"]})
        .merge_into_deltalake(str(table_path), merge_max_retries=3)
        .on("target.id = source.id")
        .when_matched_update(set={"val": "source.val"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["commit_attempts"] == [2]
    assert reconcile_calls["count"] == 1
    assert history_calls["count"] == 0

    rows = {r["id"]: r["val"] for r in DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()}
    assert rows == {1: "A", 2: "b", 3: "c"}


@requires_remove
def test_custom_metadata_forwarded_and_reserved_keys_protected(tmp_path: Path) -> None:
    """write_deltalake(mode='merge') and builder forward custom_metadata while protecting reserved keys."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    daft.from_pydict({"id": [1], "val": ["b"]}).write_deltalake(
        str(table_path),
        mode="merge",
        merge_keys=["id"],
        custom_metadata={"ticket": "OPS-42", "readVersion": 999},
    )
    h1 = DeltaTable(str(table_path)).history(limit=1)[0]
    assert h1.get("ticket") == "OPS-42"
    assert h1.get("readVersion") == 0
    assert isinstance(h1.get("daftMergeAttemptId"), str) and h1["daftMergeAttemptId"]

    (
        daft.from_pydict({"id": [2], "val": ["c"]})
        .merge_into_deltalake(str(table_path), custom_metadata={"job": "daily"})
        .on("target.id = source.id")
        .when_not_matched_insert_all()
        .execute()
    )
    h2 = DeltaTable(str(table_path)).history(limit=1)[0]
    assert h2.get("job") == "daily"
    assert h2.get("readVersion") == 1

    before_files = set(table_path.rglob("*.parquet"))
    with pytest.raises(ValueError, match="reserved"):
        daft.from_pydict({"id": [1], "val": ["x"]}).write_deltalake(
            str(table_path),
            mode="merge",
            merge_keys=["id"],
            custom_metadata={"daftMergeAttemptId": "forged"},
        )
    assert set(table_path.rglob("*.parquet")) == before_files


@requires_remove
def test_reconcile_probe_error_after_commit_preserves_committed_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If reconciliation itself throws after a commit lands, live Parquet must not be deleted."""
    from deltalake.exceptions import DeltaError

    import daft.io.delta_lake.merge_commit as merge_commit_mod

    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    orig_create = DeltaTable.create_write_transaction

    def _commit_then_fail_checkpoint(self: DeltaTable, *args: object, **kwargs: object) -> object:
        orig_create(self, *args, **kwargs)
        raise RuntimeError("simulated post-commit checkpoint failure")

    def _boom_reconcile(*args: object, **kwargs: object) -> str:
        raise DeltaError("simulated recovery probe failure")

    monkeypatch.setattr(DeltaTable, "create_write_transaction", _commit_then_fail_checkpoint)
    monkeypatch.setattr(merge_commit_mod, "_reconcile_commit_outcome", _boom_reconcile)

    with pytest.raises(RuntimeError, match="checkpoint failure"):
        (
            daft.from_pydict({"id": [1], "val": ["B"]})
            .merge_into_deltalake(str(table_path), merge_max_retries=2)
            .on("target.id = source.id")
            .when_matched_update(set={"val": "source.val"})
            .execute()
        )

    dt = DeltaTable(str(table_path))
    assert dt.version() == 1
    assert dt.to_pyarrow_table().to_pylist() == [{"id": 1, "val": "B"}]


@requires_remove
def test_local_table_dir_with_spaces_recovers_after_post_commit_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local file:// URIs containing spaces decode properly for commit reconciliation."""
    import daft.io.delta_lake.merge_commit as merge_commit_mod

    table_path = tmp_path / "empty with space"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    orig_create = DeltaTable.create_write_transaction

    def _commit_then_fail_checkpoint(self: DeltaTable, *args: object, **kwargs: object) -> object:
        orig_create(self, *args, **kwargs)
        raise RuntimeError("simulated post-commit checkpoint failure")

    monkeypatch.setattr(DeltaTable, "create_write_transaction", _commit_then_fail_checkpoint)

    summary = (
        daft.from_pydict({"id": [2], "val": ["b"]})
        .merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["version"] == [1]

    # Also verify non-CommitFailedError falls back to DeltaTable when direct probe returns missing.
    monkeypatch.setattr(merge_commit_mod, "_read_commit_json_actions", lambda *a, **kw: ("missing", []))
    summary2 = (
        daft.from_pydict({"id": [3], "val": ["c"]})
        .merge_into_deltalake(str(table_path))
        .on("target.id = source.id")
        .when_not_matched_insert_all()
        .execute()
        .to_pydict()
    )
    assert summary2["committed"] == [True]
    assert summary2["version"] == [2]

    rows = {r["id"]: r["val"] for r in DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()}
    assert rows == {1: "a", 2: "b", 3: "c"}


@requires_remove
@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"timestamp": "bad"},
        {"operation": "CUSTOM"},
        {"engineInfo": "custom"},
        {"val": float("nan")},
        {"val": float("inf")},
        {"isBlindAppend": "bad"},
        {"operationParameters": "bad"},
        {"isolationLevel": "InvalidLevel"},
        {"userId": 123},
        {"readVersion": -1},
        {"s": "\ud800"},
        {"s": "\udfff"},
        {"\ud800": "x"},
        {"n": 10**310},
        {"nested": [{"k": "\ud800"}]},
        {"nested": {"big": 10**309}},
    ],
)
def test_invalid_custom_metadata_rejected_before_staging(
    tmp_path: Path,
    bad_metadata: dict[str, object],
) -> None:
    """Invalid custom_metadata fails before staging any Parquet files."""
    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")
    before_files = set(table_path.rglob("*.parquet"))

    with pytest.raises(ValueError):
        daft.from_pydict({"id": [1], "val": ["b"]}).write_deltalake(
            str(table_path),
            mode="merge",
            merge_keys=["id"],
            custom_metadata=bad_metadata,
        )

    assert DeltaTable(str(table_path)).version() == 0
    assert set(table_path.rglob("*.parquet")) == before_files


@requires_remove
def test_pruned_commit_json_with_checkpoint_recovers_on_commit_failed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pruned standalone commit JSON backed by a checkpoint must recover as committed."""
    from deltalake.exceptions import CommitFailedError

    table_path = tmp_path / "t"
    write_deltalake(str(table_path), pa.table({"id": [1], "val": ["a"]}), mode="overwrite")

    orig_create = DeltaTable.create_write_transaction

    def _commit_checkpoint_prune_then_fail(self: DeltaTable, *args: object, **kwargs: object) -> object:
        orig_create(self, *args, **kwargs)
        DeltaTable(str(table_path)).create_checkpoint()
        (table_path / "_delta_log" / "00000000000000000001.json").unlink()
        raise CommitFailedError("simulated fault after commit, checkpoint, and log prune")

    monkeypatch.setattr(DeltaTable, "create_write_transaction", _commit_checkpoint_prune_then_fail)

    summary = (
        daft.from_pydict({"id": [1], "val": ["B"]})
        .merge_into_deltalake(str(table_path), merge_max_retries=2)
        .on("target.id = source.id")
        .when_matched_update(set={"val": "source.val"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["version"] == [1]

    dt = DeltaTable(str(table_path))
    assert dt.version() == 1
    assert dt.to_pyarrow_table().to_pylist() == [{"id": 1, "val": "B"}]


@requires_remove
def test_conflict_cleanup_in_dir_with_spaces_creates_no_encoded_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conflict retry and staged-file cleanup in a spaced directory must not create %20 siblings."""
    table_path = tmp_path / "conflict with space"
    write_deltalake(str(table_path), pa.table({"id": [1, 2], "val": ["a", "b"]}), mode="overwrite")

    orig_create = DeltaTable.create_write_transaction
    conflict_injected = {"done": False}

    def _inject_conflict_once(self: DeltaTable, *args: object, **kwargs: object) -> object:
        if not conflict_injected["done"]:
            conflict_injected["done"] = True
            write_deltalake(str(table_path), pa.table({"id": [3], "val": ["c"]}), mode="append")
        return orig_create(self, *args, **kwargs)

    monkeypatch.setattr(DeltaTable, "create_write_transaction", _inject_conflict_once)

    summary = (
        daft.from_pydict({"id": [1], "val": ["A"]})
        .merge_into_deltalake(str(table_path), merge_max_retries=3)
        .on("target.id = source.id")
        .when_matched_update(set={"val": "source.val"})
        .execute()
        .to_pydict()
    )
    assert summary["committed"] == [True]
    assert summary["commit_attempts"] == [2]
    assert not (tmp_path / "conflict%20with%20space").exists()

    rows = {r["id"]: r["val"] for r in DeltaTable(str(table_path)).to_pyarrow_table().to_pylist()}
    assert rows == {1: "A", 2: "b", 3: "c"}
