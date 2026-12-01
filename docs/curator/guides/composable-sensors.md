# Composable sensors

`cosmos_curator.sensors` composes container access, packet production, decoding, and sampling.
It supports MP4 cameras and protobuf MCAP GPS, IMU, and egotrajectory alongside the existing
`cosmos_curator.core.sensors` package.

The packages are independent during phased adoption. MP4 indexing, MCAP indexing, multimodal splitting,
data-integrity, and multimodal-caption's ego context use the new package. The shared image-embedding frame
reader and existing video/image pipeline consumers retain the legacy API. Keep each consumer's sensor data,
sampling policies, and exceptions within the same package; matching names do not make these classes interchangeable.

| Location | Responsibility |
| --- | --- |
| `containers/mp4/`, `containers/mcap/` | Container readers, stream-bound packet producers, indexes, and writers |
| `decoders/` | Encoded payloads to typed measurements |
| `data/` | Camera frames and measurement batches |
| `calibration/` | Static mountings, native NCore ITAR reads, and frame transforms |
| `sampling/` | Reference grids and existing alignment policies |
| `sensor.py`, `contracts.py` | Generic composition and shared protocols |
| `group.py`, `data/aligned_frame.py` | Shared-grid sampling and validated multi-sensor output |

Within Curator, the package imports only itself. Callers provide file-like objects, field mappings,
and clock declarations. Storage clients, discovery, catalogs, and publication belong to workflows.

Media readers, indexers, and probing helpers take open readable, seekable binary streams (`BinaryIO`).
Callers open local or remote storage and wrap in-memory media bytes in `io.BytesIO`. These APIs borrow
the stream, may change its position, and leave it open on success or failure. Custom file-like implementations
are supported without inheriting from `io.BufferedIOBase`. The new package has no `DataSource` union or
path/bytes-opening adapter; the legacy package retains its existing interface.

Containers handle physical records and seeking. Packet producers expose encoded streams and their metadata;
decoders turn packets into typed observations. `Sensor` selects observations and delegates optional sampling.
Indexes supply timestamp mappings, observation identities, and decoder setup. Each container format owns its
physical locations and decode dependencies. Index building and data-integrity checking are separate operations.

## Time and interval selection

`TimeAxis(field, clock)` selects an available timestamp field on its declared clock. Its event meaning comes
from the recording's producer; a field name or clock label alone cannot establish it. Measurement and packet-receipt
timestamps can use the same clock while describing different events. Camera DTS/PTS describe media timing; SOF/EOF/MOE
retain their source-defined event meanings. Frame readout boundaries do not imply exposure boundaries.

Containers and decoders accept `time_axes=[TimeAxis(field, clock), ...]` to declare available axes;
`Sensor(time_axis=...)` selects one of them. Each field can be declared only once. Index metadata
retains its field-to-clock mapping representation.

Clock labels do not synchronize devices. Callers apply explicitly supplied clock mappings and retain source
provenance. Missing timestamps remain missing; there is no automatic receipt-time fallback.

- `read(start_ns, exclusive_end_ns)` selects source observations in `[start_ns, exclusive_end_ns)`.
  An empty selection yields no batches. Selection preserves source order and duplicate observations.
- `sample(spec, policy=...)` aligns observations to reference timestamps using a configured sampler.
  Sampling obtains its supporting observations separately and may need data outside the reference interval.
  Supported operations retain nearest-timestamp selection and existing GPS ECEF interpolation.
- `start_ns` and `end_ns` report the earliest and latest source timestamps; `end_ns` is inclusive.
  `stream_timestamps()` yields timestamps in logical observation order, including presentation order for video.

Independent sensor reads can yield different observation counts and batch boundaries. Decoding may require
earlier packets, but those dependencies do not add measurements outside the requested interval to its output.
Measurement batches preserve duplicate and decreasing timestamps in source order, including IMU and
trajectory batches. Their validators check array shapes, dtypes and row counts without evaluating timestamp
quality. Data-integrity checks can report duplicates and resets; nearest selection and interpolation validate
the ordering their searches require. Sampling grids and video indexes retain their own ordering requirements.

## Camera frames

```python
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sensor import Sensor

# Supply index=mp4_index to reuse an existing index; otherwise it is built on demand.
with Mp4Container(source_io, time_axes=[TimeAxis("pts_ns", "media")]) as video:
    camera = Sensor(
        packets=video.packets(track_id=video.index.video.metadata.track_id),
        decoder=CpuVideoDecoder(),
        time_axis=TimeAxis("pts_ns", "media"),
    )
    for batch in camera.read(start_ns, exclusive_end_ns):
        for reference_ns, source_ns, pixels in batch.frames():
            consume(pixels)
```

`CameraData` exposes timestamps before decoding. Its `frames()` iterator is single-use; exhaust or
close it while its container is open. Frame buffers are borrowed until iteration advances. Copy
pixels to retain them. `sampling.camera.read_camera_windows` shares a decode pass across consecutive
half-open intervals; consume each window before requesting the next.

## Protobuf measurements

```python
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sensor import Sensor

decoder = ProtobufDecoder(
    gps_mapping,
    data_type=GpsData,
    time_axes=[TimeAxis("sensor_timestamp_ns", gps_clock)],
)
index = build_mcap_index(source_io, decoders={channel_id: decoder})
with McapContainer(source_io, index=index) as recording:
    gps = Sensor(
        packets=recording.packets(channel_id=channel_id),
        decoder=decoder,
        time_axis=TimeAxis("sensor_timestamp_ns", gps_clock),
    )
    for batch in gps.read(start_ns, exclusive_end_ns):
        consume(batch)
```

Use `ImuData` or `EgoTrajectory` with the corresponding mapping for those output types.
Reference protobuf definitions live in [schemas/](../../../cosmos_curator/sensors/schemas/); [examples/](../../../cosmos_curator/sensors/examples/) contains
YAML mappings for those schemas, Foxglove messages, and minimal IMU payloads.
The decoder builds message classes from each stream's embedded protobuf descriptor set. The YAML
mapper validates fields against that message's descriptor before constructing typed observations.
MCAP log and publish times stay distinct from payload measurement and host times.

Mapped optional scalars and scalar `oneof` members must be present in each decoded message;
absence raises a mapping error, as it does for absent mapped message fields. Explicit zero and
`False` values are preserved. Proto3 scalars without presence tracking retain their protobuf defaults,
and explicit YAML `default` mappings do not require a source value. Omitting a paired validity mapping
defaults validity to `True` for successfully mapped values.

Supply an existing `McapIndex` to reuse persisted metadata without scanning payloads. Without a measurement
index, source reads scan and materialize observations before selection. Indexed MCAP reads decompress selected
chunks, retaining one chunk per active iterator. Indexing supports stateless decoding with one observation per
message; it preserves source timestamps rather than evaluating their quality.

## Static extrinsics

A static mounting maps coordinates from a named source frame into a named target frame. Install
Curator's `sensors` extra to use native NCore calibration. Select the static relationships you want from
one or more NCore V4 ITAR archives by component name and stored endpoint pair. NCore composes or
inverts the selected relationships to resolve the requested direction.

```python
from cosmos_curator.sensors.calibration.itar import read_itar_extrinsics

with open("calibration.zarr.itar", "rb") as archive:
    mounting = read_itar_extrinsics(
        [(archive, [("mounting", "imu", "rig")])],
        source_frame="imu",
        target_frame="rig",
    )
```

For remote archives, supply a readable, seekable binary stream opened by the caller. The reader restores
the stream position and the native NCore edge remains usable after the stream closes.

Pass the edge as `extrinsics=mounting` when constructing a `Sensor`. Camera, GPS, IMU, and ego
trajectory batches carry that metadata through reads and supported sampling. Sensors and batches can
share the same edge, so treat its endpoints and matrix as read-only. The caller verifies that
the mounting's source frame matches the decoded measurement frame. Attaching calibration leaves the
measurements as decoded, including camera pixels and GPS antenna positions.

For camera rays in the target frame, pass a camera-to-target edge's matrix to the NCore camera model.
Use `np.asarray(mounting.T_source_target, dtype=np.float64)` to supply a native-endian matrix, including
when the caller supplied a byte-swapped edge.

Use `rebase_trajectory` to express the target body origin and orientation in the same world frame.
Use `rotate_imu` to express vectors and covariances in target axes at the original measurement origin.
For an IMU batch with orientations or orientation covariance, explicitly declare the
`orientation_world_from_sensor=True` convention, with covariance expressed in local sensor axes.
These operations are available through Python. Recipe configuration does not apply them.

## Aligned sensor groups

`SensorGroup` samples named sensors on one reference grid, using an explicit policy for each sensor.
Each window yields an `AlignedFrame`; access its payloads with `frame["gps"]` and `frame["camera"]`.
Every payload must have one row per reference timestamp and exactly match `frame.align_timestamps_ns`.
Source timestamps remain available on each payload, including the source brackets used for GPS interpolation.

The following example assumes the GPS payload timestamps and MP4 presentation timestamps already share
the same clock and epoch, with `sampling_spec` expressed on that timeline. For recordings with epoch-time
GPS and clip-relative video PTS, apply the known clock mapping before composition. Declaring the same
clock label does not convert timestamps or establish physical synchronization; the group rejects different labels.

```python
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.group import SensorGroup
from cosmos_curator.sensors.sampling.gps import GpsSampler
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor

with (
    McapContainer(mcap_io) as recording,
    Mp4Container(video_io, time_axes=[TimeAxis("pts_ns", shared_clock)]) as video,
):
    gps = Sensor(
        packets=recording.packets(channel_id=gps_channel_id),
        decoder=ProtobufDecoder(
            gps_mapping,
            data_type=GpsData,
            time_axes=[TimeAxis("sensor_timestamp_ns", shared_clock)],
        ),
        time_axis=TimeAxis("sensor_timestamp_ns", shared_clock),
        sampler=GpsSampler(),
    )
    camera = Sensor(
        packets=video.packets(track_id=video_track_id),
        decoder=CpuVideoDecoder(),
        time_axis=TimeAxis("pts_ns", shared_clock),
        sampler=NearestTimestampSampler(),
    )
    group = SensorGroup({"gps": gps, "camera": camera})
    for frame in group.sample(
        sampling_spec,
        policies={
            "gps": GpsInterpolationPolicy(max_gap_ns=1_000_000_000),
            "camera": NearestTimestampPolicy(max_delta_ns=50_000_000),
        },
    ):
        consume_aligned(frame)  # Consume lazy camera frames before advancing.
```

All configured sensors are required. Policies are checked before any sensor advances; a window that
cannot be served raises `AlignmentError` with its configured sensor ID and ends iteration. Structurally
inconsistent output raises `ValueError`. Empty reference windows yield empty aligned frames. Close
the group iterator if iteration is interrupted, and close partially consumed camera frame iterators.
Group bounds are the union of source bounds, not guaranteed common coverage; choose the reference
grid and tolerances for the intended overlap.

Grouping does not itself build indexes or inspect source bounds. Unindexed MCAP sampling currently
scans and materializes observations before alignment. IMU supports source reads but has no sampler
for reference-grid alignment; GPS, egotrajectory, and cameras have supported sampling policies.

## Ownership, indexes, and output

Containers borrow readable, seekable binary streams. Keep the source open while producers and sensors use it;
closing a container leaves its source open. Each iterator owns its logical cursor. Interleaved iterators share
serialized access to the stream; parallel independent I/O uses separately opened sources. Close interrupted
read/sample iterators to release decoder state, and avoid directly manipulating a stream while it is in use.

Indexes support metadata-only timestamp lookup. Validate source identity and compatibility before reuse;
loading an artifact does not establish that its source is unchanged. MP4 artifacts retain their existing format.
The [MCAP artifact reference](../reference/sensor-library-mcap-index-artifact.md) defines source binding,
physical locations, extraction configuration, and timestamp arrays.

Writing is separate from the sensor read API. Writers borrow empty binary sinks; callers own flushing,
publication, and cleanup of partial outputs:

- `write_mp4` encodes one frame per supplied RGB frame at an explicit constant playback rate. Its sink must be
  seekable. Callers select frames before encoding and retain original source timing in output indexes.
- `write_mcap_window` copies selected encoded messages in a half-open interval, preserving payloads, schemas,
  channel metadata, envelope timestamps, sequences, and recording order. It returns reassigned channel IDs.
- `slice_mcap_index` retains selected source timelines and extraction settings at the written MCAP's new message
  locations. It reads native output indexes without decoding payloads. Flush output before slicing its index.

The examples [decode_indexed_mp4.py](../../../examples/sensors/decode_indexed_mp4.py) and
[read_multimodal_window.py](../../../examples/sensors/read_multimodal_window.py) consume existing index
artifacts and catalogs. The latter can write and reopen one MP4 and three MCAP windows with their indexes.

## Package promotion status

The legacy package still supports the GPS `log_times_ns` field and keyed protobuf field selectors.
Workflows adopt the composable API by switching to its readers and data types together.
