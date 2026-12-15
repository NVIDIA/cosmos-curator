# Sensor Library — Agent Guidelines

## Measurement Batches

Before adding or changing a decoder, batch type, or batch conversion, read the
[measurement batch contract](../../docs/curator/guides/composable-sensors.md#measurement-batch-contract)
and its contributor checklist. Measurement outputs implement `SensorData`, including `clock`;
protocol-specific fields do not justify omitting that contract. Packet copies and clock-correlation
evidence use their own explicit contracts.

Keep representation conversion, sampling, and clock mapping separate. Add regression coverage for
the affected contract before fixing a violation; do not change existing assertions to accommodate
silent timestamp replacement, clock relabeling, sorting, or row loss.

## Package Boundary

Within Curator, modules in `cosmos_curator.sensors` may import only this package. The boundary is enforced by
`tests/cosmos_curator/sensors/test_import_boundary.py`, including a runtime import check that blocks legacy sensor
modules and workflow packages. Storage clients, discovery, catalogs, and publication belong to callers.

Media I/O APIs borrow readable, seekable binary file-like objects. Callers open storage paths/URIs, wrap
in-memory media bytes in `io.BytesIO`, and close their streams. Do not require an `io.BufferedIOBase` subclass
or add path/URI dispatch to media I/O APIs. Format readers may read, seek, and manage their own decoder state.

The legacy `cosmos_curator.core.sensors` package remains unchanged during phased adoption.
Keep the packages independent in both directions. Migrate each consumer with its associated data types,
sampling policies, and exceptions; do not mix legacy and composable objects in one sensor operation.

## Data-Integrity Kernel

`data_integrity/` stays free of CLI, table-storage, and cloud-client concerns. It may not import `argparse`, `lance`,
`pyarrow`, `boto3`, `botocore`, `smart_open`, or sensor CLI scripts. These restrictions are enforced by
`tests/cosmos_curator/sensors/data_integrity/test_kernel_boundary.py`. Workflow concerns belong in
`cosmos_curator.next.recipes.data_integrity`.

## Layer Direction

Recipes and pipelines may depend on the sensor library; the reverse is forbidden. Preserve existing validation,
error handling, timestamp provenance, and supported fields when adapting copied implementations. Keep tests for
both packages while consumers remain on the legacy API. Keep behavioral fixes separate from the package promotion.
