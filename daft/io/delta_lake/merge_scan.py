"""Delta-manifest-backed DataSource for MERGE scans (local + object stores).

Reuses Daft's native ``DataSourceTask.parquet`` with Delta ``partition_values``,
column ``stats``, and ``size_bytes`` directly from a pinned ``DeltaTable``
snapshot so MERGE:

* avoids raw ``daft.read_parquet`` object-store glob / HEAD storms,
* injects Delta partition columns (even when omitted from Parquet files),
* optionally injects the exact Delta-log relative path into ``FILE_PATH_COLUMN``,
* supports Delta partition + stats pruning and Phase-2 touched-file filtering.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import deltalake
import pyarrow as pa  # noqa: TID253
from packaging.version import parse

import daft
from daft import context, runners
from daft.daft import IOConfig, ParquetSourceConfig, StorageConfig
from daft.datatype import DataType
from daft.expressions import ExpressionsProjection
from daft.io.delta_lake._deltalake import delta_schema_to_pyarrow
from daft.io.delta_lake._visitors import convert_filter_to_stats_predicate
from daft.io.delta_lake.merge_constants import FILE_PATH_COLUMN
from daft.io.delta_lake.utils import construct_delta_file_path
from daft.io.partitioning import PartitionField
from daft.io.pushdowns import Pushdowns
from daft.io.source import DataSource, DataSourceTask
from daft.schema import Field, Schema

if TYPE_CHECKING:
    from deltalake import DeltaTable


def _build_storage_config(io_config: IOConfig | None) -> StorageConfig:
    """Construct a runner-appropriate ``StorageConfig`` for Delta MERGE scans."""
    resolved_io = context.get_context().daft_planning_config.default_io_config if io_config is None else io_config
    multithreaded_io = runners.get_or_create_runner().name != "ray"
    return StorageConfig(multithreaded_io, resolved_io)


class DeltaLakeMergeDataSource(DataSource):
    """DataSource backed by a pinned ``DeltaTable`` snapshot for MERGE phases 1 & 2."""

    def __init__(
        self,
        table: DeltaTable,
        *,
        io_config: IOConfig | None = None,
        include_file_path_column: bool = True,
        include_relative_paths: set[str] | None = None,
    ) -> None:
        self._table = table
        self._storage_config = _build_storage_config(io_config)
        self._include_file_path_column = include_file_path_column
        self._include_relative_paths = include_relative_paths

        base_schema = Schema.from_pyarrow_schema(delta_schema_to_pyarrow(table.schema()))
        if include_file_path_column:
            self._schema = Schema._from_fields([*base_schema, Field.create(FILE_PATH_COLUMN, DataType.string())])
        else:
            self._schema = base_schema

        self._parquet_config = ParquetSourceConfig(field_id_mapping=None)
        partition_columns = set(table.metadata().partition_columns)
        self._partition_fields = [
            PartitionField.create(field) for field in base_schema if field.name in partition_columns
        ]

    @property
    def name(self) -> str:
        return f"DeltaLakeMergeDataSource({self._table.metadata().name})"

    @property
    def schema(self) -> Schema:
        return self._schema

    def get_partition_fields(self) -> list[PartitionField]:
        return self._partition_fields

    def _stats_columns(self, add_actions: pa.Table) -> dict[str, tuple[str, pa.DataType]]:
        if "min" not in add_actions.schema.names or "max" not in add_actions.schema.names:
            return {}
        min_type = add_actions.schema.field("min").type
        return {f.name: (f.name, f.type) for f in (min_type.field(i) for i in range(min_type.num_fields))}

    def _skip_files_by_stats(self, add_actions: pa.Table, pushdowns: Pushdowns) -> pa.Table:
        if pushdowns.filters is None or add_actions.num_rows == 0:
            return add_actions
        predicate = convert_filter_to_stats_predicate(pushdowns.filters, self._stats_columns(add_actions))
        if predicate is None:
            return add_actions
        try:
            return add_actions.filter(predicate)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, ValueError):
            return add_actions

    async def get_tasks(self, pushdowns: Pushdowns) -> AsyncIterator[DataSourceTask]:
        add_actions = pa.table(self._table.get_add_actions())
        if add_actions.num_rows == 0:
            return

        add_actions = self._skip_files_by_stats(add_actions, pushdowns)
        is_deltalake_v1_2_or_above = parse(deltalake.__version__) >= parse("1.2.0")
        partition_field_name = "partition" if is_deltalake_v1_2_or_above else "partition_values"
        is_partitioned = (
            partition_field_name in add_actions.schema.names
            and add_actions.schema.field(partition_field_name).type.num_fields > 0
        )
        parsed_uri = urlparse(self._table.table_uri)
        scheme = parsed_uri.scheme
        base_uri = url2pathname(parsed_uri.path) if scheme.lower() == "file" else self._table.table_uri
        schema_names = add_actions.schema.names

        for task_idx in range(add_actions.num_rows):
            raw_path = add_actions["path"][task_idx].as_py()
            if self._include_relative_paths is not None and raw_path not in self._include_relative_paths:
                continue

            if is_deltalake_v1_2_or_above:
                unquoted = unquote(raw_path)
                decoded_path = unquoted if unquoted != raw_path else raw_path
            else:
                decoded_path = raw_path
            path = construct_delta_file_path(scheme, base_uri, decoded_path)

            record_count = add_actions["num_records"][task_idx].as_py() if "num_records" in schema_names else None
            size_bytes = add_actions["size_bytes"][task_idx].as_py() if "size_bytes" in schema_names else None

            arrays: dict[str, daft.Series] = {}
            if is_partitioned:
                dtype = add_actions.schema.field(partition_field_name).type
                part_values = add_actions[partition_field_name][task_idx]
                for field_idx in range(dtype.num_fields):
                    field_name = dtype.field(field_idx).name
                    field_type = dtype.field(field_idx).type
                    try:
                        arrow_arr = pa.array([part_values[field_name]], type=field_type)
                    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
                        arrow_arr = pa.array([part_values[field_name].as_py()], type=field_type)
                    arrays[field_name] = daft.Series.from_arrow(arrow_arr, field_name)

            if arrays and pushdowns.partition_filters is not None:
                part_rb = daft.recordbatch.RecordBatch.from_pydict(arrays)
                if len(part_rb.filter(ExpressionsProjection([pushdowns.partition_filters]))) == 0:
                    continue

            if self._include_file_path_column:
                arrays[FILE_PATH_COLUMN] = daft.Series.from_arrow(
                    pa.array([raw_path], type=pa.string()), FILE_PATH_COLUMN
                )

            partition_values = daft.recordbatch.RecordBatch.from_pydict(arrays) if arrays else None

            stats = None
            if "min" in schema_names and "max" in schema_names:
                min_dtype = add_actions.schema.field("min").type
                min_values = add_actions["min"][task_idx]
                max_values = add_actions["max"][task_idx]
                stat_arrays: dict[str, daft.Series] = {}
                for field_idx in range(min_dtype.num_fields):
                    field_name = min_dtype.field(field_idx).name
                    field_type = min_dtype.field(field_idx).type
                    try:
                        arrow_arr = pa.array([min_values[field_name], max_values[field_name]], type=field_type)
                    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
                        arrow_arr = pa.array(
                            [min_values[field_name].as_py(), max_values[field_name].as_py()],
                            type=field_type,
                        )
                    stat_arrays[field_name] = daft.Series.from_arrow(arrow_arr, field_name)
                if stat_arrays:
                    stats = daft.recordbatch.RecordBatch.from_pydict(stat_arrays)

            yield DataSourceTask.parquet(
                path=path,
                schema=self._schema,
                parquet_config=self._parquet_config,
                num_rows=record_count,
                storage_config=self._storage_config,
                size_bytes=size_bytes,
                pushdowns=pushdowns,
                partition_values=partition_values,
                stats=stats,
            )


__all__ = ["DeltaLakeMergeDataSource"]
