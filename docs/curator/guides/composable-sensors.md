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
| `calibration/` | ITAR calibration reads and coordinate-frame transforms |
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

## Measurement batch contract

Decoded measurement batches implement `data.sensor_data.SensorData`, including protocol-specific batches
that retain receiver fields. Its required fields are a nonempty `clock` and matching one-dimensional
`int64` arrays, `sensor_timestamps_ns` and `align_timestamps_ns`. Both arrays use nanoseconds in the same
clock. Additional measurement timestamp arrays, including LiDAR point times and interpolation brackets,
share that clock. Declaring a clock identifies existing values; changing its label does not convert them.

The operations have separate responsibilities:

| Operation | Measurement and timestamp behavior |
| --- | --- |
| Decode | Interpret packets and select the requested message family, preserving source observation order. |
| Batch | Group the supplied observations without sorting or quality filtering. Preserve supplied `align_timestamps_ns`. Use `sensor_timestamps_ns` when alignment is absent. |
| Convert representation | Change units, fields, or coordinates while preserving both timestamp arrays, their clock, row count and row order. |
| Sample | Select or interpolate using sensor timestamps; assign the requested reference grid to alignment timestamps. |
| Map clocks | Explicitly convert applicable timestamp arrays, including alignment, and update the declared clock. |
| Copy packets | Preserve encoded bytes and packet `log_time_ns` in `PacketData`, which is a different contract. |

For example, a row with `sensor_timestamps_ns=[100]` and `align_timestamps_ns=[105]` must retain both values
after converting its position to another coordinate frame. Resetting alignment to `[100]` loses the existing
alignment. Supplying a different clock label to the position conversion would not establish a clock mapping.

Batching preserves duplicate and decreasing timestamps. Data integrity assesses timestamp quality;
operations requiring ordered input check that precondition themselves. Validate shapes, dtypes and column
associations according to the concrete type: LiDAR point columns, for example, need not have the same
length as sweep timestamp arrays. A bounded batch size does not guarantee bounded total reader memory.

Recorder arrival timestamps remain available on packets and intermediate decoded sample records where
their format provides them. `PacketData` contains packet bytes and recorder times without inventing sensor
or alignment times. Clock-correlation evidence such as `PpsData` explicitly retains multiple named clocks and
is not a single-clock measurement batch. The generic decoder interface accommodates these distinct output contracts.

Concrete types also define ownership and lifetime rules. Read-only NumPy views may borrow arrays; another
owner of the underlying storage can still mutate them. Document whether buffers are borrowed or independently
owned and how long lazy data remains usable; do not assume a frozen object guarantees immutable array storage.

### Contributor checklist

When adding or changing a batch or decoder:

- Identify whether its output is a `SensorData` measurement batch, packet copy, or clock-correlation evidence.
  Reuse the corresponding contract and existing array validators; document format-specific field meanings.
- Test clock propagation, including empty measurement batches, and preserve distinct sensor/alignment
  timestamps through both direct conversions and any composed conversion path. Clock changes must be explicit.
- Test source row order, duplicates and decreasing timestamps, relevant shape/dtype validation, and ownership
  behavior. Keep message-family selection separate from quality filtering during batching.
- For packet-copy paths, verify original bytes and `log_time_ns` survive. For sampling or clock mapping,
  test the intended reference grid or converted timestamp fields instead of relaxing preservation assertions.

The protocols describe these obligations; a generic `BatchT` annotation does not enforce them automatically.

## Time and interval selection

`TimeAxis(field, clock)` selects an available timestamp field on its declared clock. Its event meaning comes
from the recording's producer; a field name or clock label alone cannot establish it. Measurement and packet-receipt
timestamps can use the same clock while describing different events. Camera DTS/PTS describe media timing; SOF/EOF/MOE
retain their source-defined event meanings. Frame readout boundaries do not imply exposure boundaries.

Containers and decoders accept `time_axes=[TimeAxis(field, clock), ...]` to declare available axes;
`Sensor(time_axis=...)` selects one of them. Each field can be declared only once. Index metadata
retains its field-to-clock mapping representation.

Each measurement batch declares one `clock`, shared by `sensor_timestamps_ns`, `align_timestamps_ns`, and any
interpolation brackets. Reads preserve explicitly supplied alignment timestamps; the protobuf mapper defaults missing
alignment timestamps to sensor times. Explicitly mapped sensor and alignment fields require matching clock declarations.
Conflicting clocks fail instead of relabeling values. Recorder arrival times remain on packets and decoded sample
records; measurement batches do not carry a second recorder clock.

Sampling selects measurements using `sensor_timestamps_ns`, including index selection, nearest-distance tolerances and
interpolation brackets. A previous alignment grid does not affect selection. The output's `align_timestamps_ns` is the
new requested grid. Apply an explicit clock mapping before comparing measurements against reference times on another
clock. Ordinary interval reads continue to use their configured `TimeAxis` and preserve both returned timestamp arrays.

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

## Clock-mapped sensor views

Clock configuration is shared in `cosmos_curator.sensors.clock_config`: `ClockMappingConfig` describes explicit
pairs, PPS/TIME evidence references, and chains; `ClockMappingStep` names a chain step and its optional inverse.
`clock_mapping_endpoints()` resolves input/output clock names. `validate_clock_mappings()` checks every definition,
including unused entries. `validate_sensor_clock_mapping()` checks each selected sensor against its mapping's input
and the required destination clock when those declarations are available. Different sensor input clocks are allowed;
their selected views must agree on the destination clock. Actual index clocks remain checked when inputs are read.

Recipes declare which mapping forms they can construct. Captioning and CoC accept explicit pairs and chains;
evidence-based recipes supply PPS/TIME readings separately. Configuration validation does not open evidence sources
or import their decoders. It checks references and clock connections; numerical common support is checked when
`ClockMap` and `ClockMapChain` are constructed from the actual readings. Connected declarations can therefore pass
configuration validation but fail construction if their supported intervals do not overlap.

For configured PPS and NovAtel TIME maps, `sensor` names an evidence batch supplied by the caller.

```yaml
clock_mappings:
  recorder_to_ptp:
    kind: paired_readings
    sensor: recorder_pps
    source_clock: recorder_host
    target_clock: ptp
    max_extrapolation_ns: 100000000
  gps_to_utc:
    kind: novatel_time
    sensor: receiver_time
    source_clock: novatel_gps
    target_clock: utc
```

With the YAML parsed and both evidence batches decoded, build the named maps or construct the same two maps directly.

```python
from cosmos_curator.sensors.clock_config import ClockMappingConfig, build_clock_mappings

specs = {name: ClockMappingConfig.model_validate(fields) for name, fields in config["clock_mappings"].items()}
mappings = build_clock_mappings(specs, evidence={"recorder_pps": pps_batch, "receiver_time": time_batch})

recorder_to_ptp = pps_batch.clock_map("recorder_host", "ptp", max_gap_ns=2_000_000_000, max_extrapolation_ns=100_000_000)
gps_to_utc = time_batch.utc_clock_map(source_clock="novatel_gps")
```

`max_gap_ns` limits the source-clock gap between eligible readings and defaults to two seconds.
The configured TIME map uses the qualification defaults of `utc_clock_map()`
and requires the declared source clock to match `time_batch.clock`.

`ClockMap` describes measured integer-nanosecond correspondences between two named clocks. It interpolates within
the recorded interval using integer arithmetic and half-even rounding. Extrapolation is disabled by default.
`max_extrapolation_ns` explicitly permits extending the first and last segments by a bounded duration in the
source clock. `source_support_ns` and `target_support_ns` include that permitted extension; the recorded pairs
remain unchanged. Configurations whose permitted endpoints overflow target `int64` timestamps are rejected.
`ClockMapChain` applies connected maps in order, enforcing each map's bound and retaining its knots and rounding.
Neither type infers synchronization.

```python
from cosmos_curator.sensors.clocks import ClockMap

mapping = ClockMap(
    source_clock,
    target_clock,
    source_readings_ns,
    target_readings_ns,
    max_extrapolation_ns=1_000_000_000,  # Permit up to one source-clock second beyond each recorded endpoint.
)
sensor = Sensor(
    packets=packets,
    decoder=decoder,
    time_axis=source_time_axis,
    clock_mapping=mapping,
    coverage="require_full",
)
```

The mapped sensor selects and samples on the target clock, including camera PTS selected as `sensor_timestamps_ns`.
Source indexes, payload bytes and caller arrays remain unchanged. `source_time_axis` retains the original declaration;
`time_axis` reports the mapped alignment clock. Lazy camera decoding retains its single-pass ownership rules.

`coverage="require_full"` is the default and rejects measurements outside the permitted mapping interval, including
any explicit extrapolation allowance. To omit those measurements, callers must explicitly select
`coverage="supported_interval"`; exclusions are counted in `omitted_observations`.
Queries outside the mapped view fail under either policy.
Sequential iteration can yield earlier batches before discovering an unsupported measurement and raising.
`inverse()` retains the same numeric extrapolation limit, interpreted in the inverse map's source clock.
`omitted_observations` counts exclusions due to clock-map coverage, rather than interval selection. It resets for
each `read()`, `sample()`, or `iter_batches()` traversal. Indexed views count from metadata, including cached
positions; sequential iteration counts omissions as observations are read.

## Sequential batches and packet copies

`iter_batches(batch_size=N)` yields bounded measurement batches before reaching end-of-file, including a final
partial batch. Close an interrupted iterator to release its decoder and source cursor. This bounds batch size;
it does not change the existing unindexed `read`/`sample` materialization or an index's memory requirements.

Measurement batches preserve source order, including duplicate and decreasing sensor or alignment timestamps.
`iter_batches()` does not sort observations or split batches at non-increasing timestamps. Data integrity can inspect and
report those sequences. Nearest selection and interpolation validate the timestamp ordering they need when called;
clock-map correspondences, sampling grids, and video indexes retain their own ordering requirements.

`PacketDecoder(time_axes=[TimeAxis("log_time_ns", recorder_clock)])` produces `PacketData` instead of measurements.
Its `log_time_ns` array and `data: tuple[bytes, ...]` retain recorder readings and original payload references in source order,
including duplicates and decreasing recorder readings. Optional packet validation checks protocol integrity without decoding measurements.
The payload tuple is immutable and retains the original packet bytes without copying them.
Packet batches do not have measurement/alignment timestamp arrays and reject clock mapping and resampling.

## LiDAR batches

`LidarData` stores row timestamps and point arrays separately. XYZ, per-point timestamps, and optional intensity,
ring, return and association arrays use read-only views. `points_timestamps_ns` is a one-dimensional `int64` array
in the same order as the other point columns. Use a data integrity metric to assess timestamp ordering when
the source is expected to emit points in time order. `LidarMetadata` identifies the coordinate frame,
motion-compensation state and optional sensor model.

The batch's `clock` applies to `sensor_timestamps_ns`, `align_timestamps_ns`, and `points_timestamps_ns`.
The batch clock adapter converts all three arrays together, retaining point associations and XYZ coordinates.
Every per-point time must be within mapping support, even when all row timestamps are supported.
For a motion-compensated batch, the mapped alignment times must still refer to the instants used to position its points.
Clock arithmetic in `clocks.py` remains independent of measurement batch types.

### Hesai P128 decoding

`HesaiP128Decoder` uses Hydra to decode Pandar128E3X protocol 1.4 UDP payloads. Supply
one complete payload per `Packet`, its recorder arrival `log_time_ns`, per-laser
`HesaiP128Intrinsics`, and an explicit device clock. Each MCAP message on the selected channel
contains one UDP payload. Load the channel's intrinsics before constructing the decoder.

```python
from contextlib import closing

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.hesai.hydra import HesaiP128Decoder
from cosmos_curator.sensors.intrinsics.hesai import hesai_p128_intrinsics_from_mcap
from cosmos_curator.sensors.sensor import Sensor

axis = TimeAxis("sensor_timestamp_ns", "lidar_device")
with McapContainer(source_io) as recording:
    intrinsics = hesai_p128_intrinsics_from_mcap(recording, channel_id=channel_id)
    lidar = Sensor(
        packets=recording.packets(channel_id=channel_id),
        decoder=HesaiP128Decoder(intrinsics, time_axes=[axis]),
        time_axis=axis,
    )
    with closing(lidar.iter_batches(batch_size=4)) as batches:
        for batch in batches:
            consume(batch.points_xyz, batch.points_timestamps_ns)
```

Channel metadata specifies `sensor_model` (`Pandar128E3X`), `intrinsics_schema`
(`cosmos_curator.sensors.lidar.v1.HesaiP128Intrinsics`), and `intrinsics_attachment` (the name of the
`application/protobuf` attachment). The reader accepts legacy `calibration_csv` metadata on channels
without a binary attachment reference.

Use an unindexed packet producer for sweep decoding: packet index rows are not sweep
rows. Hydra emits points accumulated at azimuth wraps; the first emitted segment can
be a partial rotation, and the unfinished final rotation is discarded. Each output
row's `sensor_timestamps_ns` is its earliest retained point time; `align_timestamps_ns`
initially matches it. `points_align_index` identifies the owning row for each point.
Point columns are sorted together by `points_timestamps_ns` within each batch.

XYZ is in metres in the P128 sensor-body frame: origin at the receptor centre,
X away from the connector, Z toward the top, and Y completing a right-handed system.
No rig transform or motion compensation is applied. Times are derived from device
calendar fields and firing offsets, not `log_time_ns`. Hydra requires a UTC-configured
worker to avoid a local-timezone shift; the adapter rejects other configurations
without changing the process timezone. That requirement does not establish that the
device clock is synchronized to UTC. Hydra uses floating-point epoch seconds internally,
so integer-nanosecond output does not imply nanosecond precision.

For packet-level processing, `decoder.decode_packets(producer.scan())` yields one
point-array result per packet, including empty results, with its sequence and
`log_time_ns`. Duplicate returns are filtered using Hydra's configured distance
threshold; surviving points have no return-type label. Every decoding pass owns
independent state. Hydra loads intrinsics from a temporary CSV during construction;
the file is deleted before decoding begins. Packet CRC validation is not provided by Hydra.

### Sweep sampling and point selection

Attach `sampling.lidar.LidarSweepSampler()` to a LiDAR `Sensor` to associate one whole sweep with each
requested reference using `NearestTimestampPolicy`. Selection uses the source `sensor_timestamps_ns`;
the producer defines what instant that sweep time represents. Midpoint ties choose the earlier sweep,
and `max_delta_ns` bounds its distance from the reference. Output `align_timestamps_ns` contains the
requested references, while point times, coordinates, optional point columns and extrinsics are retained.
The references and source times must use the same clock, either already shared or explicitly mapped by `Sensor`.

```python
from cosmos_curator.sensors.sampling.lidar import LidarSweepSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor

lidar = Sensor(
    packets=producer,
    decoder=decoder,
    time_axis=axis,
    sampler=LidarSweepSampler(),
)
for batch in lidar.sample(sampling_spec, policy=NearestTimestampPolicy(max_delta_ns=50_000_000)):
    consume(batch)
```

Each input row must represent a complete sweep. Reusing a sweep for multiple references duplicates its
point set, so choose sampling-window sizes with that memory cost in mind. `points_align_index` identifies
which output row owns each copy; source point order and optional `points_sweep_index` values are preserved.
An existing empty sweep remains empty; missing source sweeps or exceeded tolerances raise `AlignmentError`.
Association does not transform coordinates or compensate motion. The sampler rejects already-compensated
input because changing its alignment time would relabel the coordinate reference pose.

For a point-time window instead, call `sampling.lidar.select_lidar_points(batch, start_ns, exclusive_end_ns)`.
It selects `[start_ns, exclusive_end_ns)` using `points_timestamps_ns` on the batch clock, keeps all point
columns together, and removes rows without selected points. Multi-row batches require `points_align_index`;
a single-row batch may omit it. Empty output preserves optional-column presence and dtypes.
Original row timestamps and `points_sweep_index` values are retained; only `points_align_index` is compacted.
This also preserves the coordinate reference times of already-compensated points.

Scan the source sweeps before applying point selection: filtering sweep reference times with `Sensor.read()`
first can exclude sweeps whose later points fall inside the desired point window.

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

Use an FFmpeg-backed sensor as a reference for indexed MP4 reads and nearest sampling.
With `ffprobe` and `ffmpeg` on PATH, pass `FfmpegMp4Decoder` directly to `Sensor` and omit
`packets`.

Constructing `FfmpegMp4Decoder` stages the MP4 once and runs `ffprobe` to **decode every frame
of the selected track**. This establishes presentation order for `decoder.index` independently
of `Mp4Container`. For each batch whose frames you consume, `ffmpeg` decodes the staged MP4
again from the start of the track to produce RGB pixels. Keep the decoder open while iterating.

```python
from cosmos_curator.sensors.containers.mp4.ffmpeg import FfmpegMp4Decoder
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sensor import Sensor

axis = TimeAxis("pts_ns", "media")
with FfmpegMp4Decoder(source_io, time_axes=[axis]) as decoder:
    camera = Sensor(decoder=decoder, time_axis=axis, sampler=NearestTimestampSampler())
    for batch in camera.read(start_ns, exclusive_end_ns):
        for reference_ns, source_ns, pixels in batch.frames():
            consume(pixels)
```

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
Packets and decoded observations expose the MCAP envelope fields `log_time` and
`publish_time` in `timestamps_ns` under the keys `log_time_ns` and
`publish_time_ns`, respectively. The recording's clock contract defines what
each timestamp represents.

The composable GPS, IMU, and ego-trajectory schemas reserve the former payload field
`host_timestamp_ns` (field 2). Remove `fields.host_timestamp_ns` from saved YAML mappings and
remove any corresponding time-axis declarations. Existing MCAPs can be read with the updated
mappings. If a recording stored an arrival timestamp only in that payload field, read the value
using the recording's embedded protobuf descriptor.
If `mcap-index` rejects a cached index after you update its mapping or time axes,
regenerate the index at a new output location.

Mapped optional scalars and scalar `oneof` members must be present in each decoded message;
absence raises a mapping error, as it does for absent mapped message fields. Explicit zero and
`False` values are preserved. Proto3 scalars without presence tracking retain their protobuf defaults,
and explicit YAML `default` mappings do not require a source value. Omitting a paired validity mapping
defaults validity to `True` for successfully mapped values.

Supply an existing `McapIndex` to reuse persisted metadata without scanning payloads. Without a measurement
index, source reads scan and materialize observations before selection. Indexed MCAP reads decompress selected
chunks, retaining one chunk per active iterator. Indexing supports stateless decoding with one observation per
message; it preserves source timestamps rather than evaluating their quality.

### Encode Curator Protobuf measurements

Use `encode_gps_batch`, `encode_imu_batch`, or `encode_ego_trajectory_batch` from
`cosmos_curator.sensors.encoders.curator_protobuf` to produce one payload per batch row in input order.
For MCAP, register the schema with `writer.register_schema(*protobuf_schema(GpsSample))` (or the
corresponding IMU or trajectory class); it supplies the name, the `"protobuf"` encoding, and the
descriptor bytes.

The payload stores nonnegative `sensor_timestamps_ns` unchanged on the batch's `clock`.
Readers interpret their epoch and counting rules using source-format or ingestion context,
including the clock declared in reader configuration or a measurement index. Apply an explicit
clock mapping when a downstream consumer needs another timeline. Supply MCAP `log_time` and
`publish_time` separately when writing.
The payload has no fields for alignment timestamps, altitude reference, coordinate frames, or
extrinsics. Preserve the applicable metadata separately and supply it to the reader.
For ego trajectory v1, supply sensor-body poses in clip-local ENU. The encoder checks the batch's
world frame against `enu_world_frame` (default `"world_enu"`). If the batch sets `body_frame`, it must
equal the declared `sensor_body_frame`, so vehicle or rig poses are not written as sensor poses;
rebase them onto the sensor first. An unlabeled batch is encoded as given. Callers establish what those labels
mean and convert timestamps and poses upstream as needed.

The encoders preserve measurements and validity supported by both the batch and the schema.
GPS ENU velocity is encoded as course (degrees clockwise from north), horizontal speed, and climb.
Speed requires valid east and north components and a finite result. Course also requires nonzero
horizontal motion. Climb requires a valid, finite up component. The reference GPS mapping does
not read these fields back into `GpsData`.

The encoder checks sensor timestamps on call, before yielding any payloads. Keep the batch's
backing arrays unchanged from the call until iteration finishes.

GPS covariance, fix type, sequence, and interpolation brackets, along with IMU orientation
and covariance, are outside the encoded representation. Absent optional measurements read as zero
with false validity when the reader maps both the measurement and its validity field. Use the full
[IMU mapping](../../../cosmos_curator/sensors/examples/imu_protobuf_mapping.yaml) to preserve
encoded validity flags. Mappings that omit validity fields use reader defaults; for example,
the minimal IMU mapping reads an absent temperature as zero with validity true.
An absent sequence counter reads as zero when mapped. Omit the mapping if the channel has no
sequence counter, since these Protobuf scalars do not distinguish absence from an explicit zero.

### GPS altitude and validity

All heights in a `GpsData` batch share its `altitude_reference`. The default is
`wgs84_ellipsoidal`. Set `altitude_reference="mean_sea_level"` when constructing a batch
from known mean sea level heights. The third column of `GpsData.position_valid` records the
altitude validity declared by the producer or mapping. Check finiteness before using a height.
The [Sensor Library GpsSample mapping](../../../cosmos_curator/sensors/examples/gps_protobuf_mapping.yaml)
and [Sensor Library LocationFix mapping](../../../cosmos_curator/sensors/examples/foxglove_location_fix_protobuf_mapping.yaml)
use the default. To read a source known to report mean sea level height, set
`altitude_reference: mean_sea_level` alongside `fields` in the GPS mapping YAML.
This setting labels the entire batch and preserves the altitude values in the source.

Keep heights with different references in separate batches unless you convert them to a
common reference. Nearest selection retains the source reference. WGS-84 3D interpolation
requires valid ellipsoidal heights and raises `AlignmentError` with reason
`gps_incompatible_altitude_reference` for mean sea level input.

- [NovAtel OEM7 BESTPOS](https://docs.novatel.com/OEM7/Content/Logs/BESTPOS.htm) reports MSL height
  and signed undulation in meters. Add them to obtain ellipsoidal height after verifying the datum.
  Differential fixes may report WGS-84 (ID 61) while using the correction source's datum, so verify
  each source interval. A usable solution requires `SOL_COMPUTED` and a position type other than
  `NONE`. Check finiteness per axis and coordinate bounds for latitude and longitude.
- [u-blox F9 TIM 2.22, protocol 29.22, UBX-NAV-PVT](https://content.u-blox.com/sites/default/files/documents/u-blox-F9-TIM-2.22_InterfaceDescription_UBX-23004791.pdf#page=138)
  reports ellipsoidal `height` and mean sea level `hMSL` in millimeters. After establishing the datum,
  divide `height` by 1,000. `fixType` classifies the solution, `gnssFixOK` signals that it passed
  receiver filters, and `invalidLlh` invalidates latitude, longitude and both heights. A passing 2D
  fix can use latitude and longitude with altitude invalid. `hAcc` and `vAcc` are accuracy estimates.

A NovAtel converter that writes ellipsoidal `GpsSample` heights produces the same height
in both `GpsSample` and `foxglove.LocationFix`. For example, 18.97 m MSL plus −32.20 m
undulation gives −13.23 m ellipsoidal. Reconvert older NovAtel recordings with a converter
that writes ellipsoidal `GpsSample` heights before using the default mapping. The [LocationFix schema](https://docs.foxglove.dev/docs/sdk/schemas/location-fix)
specifies meters, which the [Foxglove 3D panel](https://docs.foxglove.dev/docs/visualization/panels/3d#3d-map-custom-layer)
interprets as WGS-84 ellipsoidal height. The example `LocationFix` mapping assumes
valid position coordinates.

### Encode Foxglove Protobuf measurements

Use `encode_location_fix_batch(gps, frame_id="gnss")` or `encode_pose_in_frame_batch(trajectory)`
from `cosmos_curator.sensors.encoders.foxglove_protobuf` to produce one payload per batch row in
input order. Register the schema with `writer.register_schema(*protobuf_schema(LocationFix))`
or the corresponding `PoseInFrame` class. `protobuf_schema` includes all descriptor dependencies.

The encoders preserve `sensor_timestamps_ns`. Callers apply any clock mapping upstream.
Supply MCAP `log_time` and `publish_time` separately and keep the batch arrays unchanged
until iteration finishes.

`LocationFix` requires valid WGS-84 coordinates and ellipsoidal altitude. `frame_id` names the
GNSS sensor frame. A valid satellite count is written as metadata. `PoseInFrame` preserves
position and XYZW orientation and uses the batch's parent frame as `frame_id`.

On readback, both shipped mappings default alignment time to sensor time. The GPS mapping
ignores the sensor frame and satellite count metadata. The trajectory decoder takes the parent
frame from its configuration and leaves the body frame unset. Preserve distinct alignment times
and any frame information you need separately.

Both encoders reject a batch containing invalid measurements before yielding any payloads.
To skip invalid measurements instead, select valid rows and their MCAP timestamps together
before encoding.

## Static extrinsics

A static extrinsic transform maps coordinates from a named source frame into a named target frame.
The standalone `cosmos-curator-sensors` package includes the calibration dependencies.
With the full Curator distribution, use its `sensors` extra. Select static transforms from one
or more NCore V4 ITAR archives by component name and stored source and target frames. NCore composes
or inverts the selected transforms to resolve the requested direction. Set `component_name` to the
pose component name stored in your archive.

```python
from cosmos_curator.sensors.calibration.itar import read_itar_extrinsics

with open("calibration.zarr.itar", "rb") as archive:
    imu_to_rig = read_itar_extrinsics(
        [(archive, [(component_name, "imu", "rig")])],
        source_frame="imu",
        target_frame="rig",
    )
```

For remote archives, supply a readable, seekable binary stream opened by the caller. The reader restores
the stream position and the native NCore edge remains usable after the stream closes.

Pass `extrinsics=imu_to_rig` when constructing an IMU `Sensor`. Camera, GPS, IMU, and ego
trajectory batches carry extrinsics metadata through reads and supported sampling. Sensors and batches
can share the same transform, so treat its frame names and matrix as read-only. Verify that the source
frame matches the decoded measurement frame. Attaching calibration leaves the measurements as decoded,
including camera pixels and GPS antenna positions.

For camera rays in the target frame, pass the camera-to-target transform's matrix to the NCore camera
model. Use `np.asarray(camera_to_target.T_source_target, dtype=np.float64)` to supply a native-endian
matrix, including when the caller supplied a byte-swapped edge.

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
for reference-grid alignment; GPS, egotrajectory, cameras and LiDAR sweeps have supported sampling policies.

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
- `open_mcap_writer` writes serialized messages into one or more MCAP channels, with optional schemas and
  attachments. The context starts the writer and finishes it on successful exit; callers must not call
  `start()` or `finish()` on the returned writer. It accepts write/tell-only sinks and can
  [collect additional clock timelines while writing](../reference/sensor-library-mcap-index-artifact.md#collecting-an-index-while-writing-an-mcap).
- `write_mcap_window` copies selected encoded messages in a half-open interval, preserving payloads, schemas,
  channel metadata, envelope timestamps, sequences, and recording order. It returns reassigned channel IDs.
- `slice_mcap_index` retains selected source timelines and extraction settings at the written MCAP's new message
  locations. It reads native output indexes without decoding payloads. Flush output before slicing its index.

The examples [decode_indexed_mp4.py](../../../examples/sensors/decode_indexed_mp4.py) and
[read_multimodal_window.py](../../../examples/sensors/read_multimodal_window.py) consume existing index
artifacts and catalogs. The latter can write and reopen one MP4 and three MCAP windows with their indexes.

## Package promotion status

Shared MP4 parsers and indexes, sensor data and validation, alignment policies and algorithms, protobuf
field mapping, and the data-integrity kernel live in `cosmos_curator.sensors`. Remaining legacy readers
retain their existing implementations while their workflows migrate to the composable API.
Keyed protobuf field selectors remain supported; the legacy library keeps its existing timestamp fields.

## NovAtel packet measurements

Use `decoders.novatel.NovatelEdieDecoder` with an OEM7 packet producer for BESTPOS,
RAWIMUSX, INSPVAX and TIME measurements. See the [NovAtel decoder guide](../design/novatel-edie-decoder.md)
for composition, timestamp semantics, strict failure behavior and explicit GPS,
IMU, trajectory and clock-evidence views.
