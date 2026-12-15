<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NovAtel measurements through EDIE

`NovatelEdieDecoder` composes any packet producer that yields complete OEM7
binary packets with NovAtel's MIT-licensed EDIE SDK. The producer owns recording
access; the decoder validates packets, selects a message type and constructs
read-only NumPy batches. It supports long and short binary headers and these
message types:

| Batch | Message | Explicit derived view |
| --- | --- | --- |
| `NovatelBestposData` | BESTPOS position, uncertainty, datum, station and status fields | `position_validity()`, then `to_gps(position_valid=...)` |
| `NovatelRawimusxData` | RAWIMUSX original counts, model, status and body week/seconds | `imu_validity()`, then `to_imu(...)` |
| `NovatelInspvaxData` | INSPVAX position, attitude, velocity, uncertainty and status | `to_enu(origin=..., body_frame=...)`, then `to_trajectory(pose_valid=...)` |
| `NovatelTimeData` | TIME receiver-clock corrections and UTC fields | `utc_clock_map(source_clock=..., target_clock=...)` |

## Shared measurement contract

GPS, IMU and trajectory follow the same sequence: decode, qualify, convert.
Decoding selects the message type and establishes `sensor_timestamps_ns` before
interval selection or clock-map coverage checks. Qualification returns Boolean
arrays; conversion consumes those declarations and checks numerical usability.
Neither qualification nor conversion filters or sorts rows, changes either
timestamp array, or changes `clock`. Both timestamp arrays share that clock;
clock mapping and temporal sampling are separate operations.

| Output | Measurement time in the receiver GPS-reference clock | Qualification | Conversion |
| --- | --- | --- | --- |
| `GpsData` | BESTPOS header week/milliseconds | `position_validity()` | `to_gps(position_valid=...)` |
| `ImuData` | RAWIMUSX body week/seconds by default; explicit header selection available | `imu_validity()` | `to_imu(...)` with per-component declarations |
| `EgoTrajectory` | INSPVAX header week/milliseconds | `pose_validity()` | `to_enu(origin=..., world_frame=..., body_frame=...)`, then `to_trajectory(pose_valid=...)` |

BESTPOS and INSPVAX have no alternative message-body measurement timestamp, so
their convenience decoders need no timestamp-source selector. IMU acceleration
and angular velocity can qualify independently by axis. Trajectory conversion
requires a concrete fixed ENU origin and explicit frame identifiers. Its invalid
rows use the generic `EgoTrajectory` zero-position/identity-quaternion contract;
GPS and IMU retain numerical measurements alongside their validity arrays.
Receiver-specific fields remain accessible in the decoded protocol batches.

## Compose sensors or convert batches explicitly

For an MCAP containing complete OEM7 packet payloads, supply an open seekable
binary `source`, the three channel IDs and a caller-selected `EnuOrigin` named
`origin`. The frame identifiers below must describe the recorded INSPVAX poses.
These sensors emit generic batches using the same qualification and conversion
steps available on the protocol batches:

```python
from contextlib import closing

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.novatel import (
    NovatelGpsDecoder,
    NovatelImuDecoder,
    NovatelTrajectoryDecoder,
)
from cosmos_curator.sensors.sensor import Sensor

axis = TimeAxis("sensor_timestamp_ns", "novatel_gps_reference")
with McapContainer(source) as recording:
    gps_sensor = Sensor(
        packets=recording.packets(channel_id=gps_channel_id),
        decoder=NovatelGpsDecoder(time_axes=[axis]),
        time_axis=axis,
    )
    imu_sensor = Sensor(
        packets=recording.packets(channel_id=imu_channel_id),
        decoder=NovatelImuDecoder(
            time_axes=[axis],
            axes_frame="imu_front",
            sensor_timestamp_source="message_body",  # Default; or "message_header".
        ),
        time_axis=axis,
    )
    trajectory_sensor = Sensor(
        packets=recording.packets(channel_id=trajectory_channel_id),
        decoder=NovatelTrajectoryDecoder(
            time_axes=[axis],
            origin=origin,
            world_frame="local_enu",
            body_frame="ins_output",
        ),
        time_axis=axis,
    )
    for sensor in (gps_sensor, imu_sensor, trajectory_sensor):
        with closing(sensor.iter_batches(batch_size=256)) as batches:
            for batch in batches:
                # Consume each batch while the recording remains open.
                ...
```

Each sensor can be read independently; sharing a clock label does not align its
rows with another sensor. Other containers can supply the packet producers.
To retain receiver-specific fields, use `NovatelEdieDecoder` with the appropriate
`data_type`: `NovatelBestposData`, `NovatelRawimusxData` or `NovatelInspvaxData`.
Given those decoded batches as `bestpos`, `rawimusx` and `inspvax`, the equivalent
lower-level conversions with default qualification are:

```python
gps = bestpos.to_gps(position_valid=bestpos.position_validity())

quality = rawimusx.imu_validity()
imu = rawimusx.to_imu(
    axes_frame="imu_front",
    linear_acceleration_valid=quality.linear_acceleration_valid,
    angular_velocity_valid=quality.angular_velocity_valid,
    temperature_valid=quality.temperature_valid,
)

qualified = inspvax.pose_validity()
enu = inspvax.to_enu(origin=origin, world_frame="local_enu", body_frame="ins_output")
trajectory = enu.to_trajectory(pose_valid=qualified)
```

`BatchConversionDecoder` can compose these explicit batch operations during
sensor batching, including conversions that retain the richer INSPVAX type.
Its callable must preserve row count, order, both timestamp arrays and clock.

## GPS qualification and conversion

`position_validity()` computes a per-row Boolean declaration from `SOL_COMPUTED`
and an explicit set of accepted position types. It does not filter measurements
or check coordinate geometry. Its default policy accepts these documented
[BESTPOS position types](https://docs.novatel.com/OEM7/Content/Logs/BESTPOS.htm):

- Fixed and propagated: `FIXEDPOS`, `FIXEDHEIGHT`, `PROPAGATED`.
- GNSS: `SINGLE`, `PSRDIFF`, `WAAS`, `L1_FLOAT`, `NARROW_FLOAT`, `L1_INT`, `WIDE_INT`, `NARROW_INT`.
- INS: `INS_SBAS`, `INS_PSRSP`, `INS_PSRDIFF`, `INS_RTKFLOAT`, `INS_RTKFIXED`, `EXT_CONSTRAINED`.
- PPP: `PPP_CONVERGING`, `PPP`, `INS_PPP_CONVERGING`, `INS_PPP`, `PPP_BASIC_CONVERGING`,
  `PPP_BASIC`, `INS_PPP_BASIC_CONVERGING`, `INS_PPP_BASIC`.
- `OPERATIONAL`.

The defaults exclude `NONE`, velocity-only types, reserved/unknown codes,
`WARNING` and `OUT_OF_BOUNDS`. This is library policy, not an accuracy guarantee.
Fixed, propagated and converging positions qualify by default; applications
requiring a narrower set choose their own policy. An empty accepted set qualifies
no rows. Callers may deliberately accept additional uint32 codes, but a solution
must still report `SOL_COMPUTED`.

`to_gps(position_valid=qualified)` requires a Boolean array of shape `(N,)`,
retains every row, and combines the declarations with per-coordinate geometry
checks to populate `(N, 3)` `GpsData.position_valid`. A true declaration cannot
make an unusable coordinate valid. Latitude, longitude and timestamp arrays share
storage with the source through read-only views; altitude and per-coordinate
validity are computed. Satellite-count validity uses the supplied qualification
independently of coordinate geometry. Receiver status and uncertainty remain in
the source BESTPOS batch. Neither operation changes either timestamp array or
`clock`.

The conversion normalizes directly corresponding
[BESTPOS position types](https://docs.novatel.com/OEM7/Content/Logs/BESTPOS.htm)
into the existing generic `GpsFixType` categories:

| BESTPOS position type | `GpsData.fix_type` |
| --- | --- |
| `SINGLE` (16) | `FIX_3D` |
| `PSRDIFF`, `WAAS` (17, 18) | `DIFFERENTIAL` |
| `PROPAGATED` (19) | `EXTRAPOLATED` |
| `L1_FLOAT`, `NARROW_FLOAT` (32, 34) | `RTK_FLOAT` |
| `L1_INT`, `WIDE_INT`, `NARROW_INT` (48, 49, 50) | `RTK_FIXED` |
| All other types, including unknown codes | `NO_FIX_OR_UNKNOWN` |

Classification is independent of solution-status qualification, numerical checks
and the caller's `position_valid` declaration. `NO_FIX_OR_UNKNOWN` can therefore
mean an unrepresented classification for a usable position; it does not override
position validity. In particular, configured fixed positions/heights, PPP and
INS-derived classes have no mapping here. INS classes describing the last
position update are not promoted to a current GNSS fix category. The original
receiver classification and uncertainty remain in `NovatelBestposData`;
persisting only `GpsData` loses those details. Generic accuracy, covariance,
velocity and DOP fields remain unset.

`NovatelGpsDecoder` composes these steps when a sensor should emit `GpsData`
directly. Its `accepted_position_types` constructor option uses the same defaults
as `position_validity()`, or accepts caller-selected integer codes and EDIE's
named `SolType` members. The decoder snapshots the set during construction;
later caller mutations cannot change its policy. The lower-level BESTPOS decoder
remains available for callers making their own qualification decisions.

## INSPVAX pose representations

`NovatelInspvaxData.pose` is either `NovatelInspvaxGeodeticPose` or
`NovatelInspvaxEnuPose`. Decoding produces the geodetic variant, retaining all
23 message-body fields across the pose payload and common receiver columns.
The pose holds reported latitude/longitude/MSL height and roll/pitch/azimuth;
status, velocity, uncertainty and undulation remain on the batch.

`to_enu(origin=..., body_frame=...)` returns another `NovatelInspvaxData`, replacing only the
pose payload with Cartesian position and XYZW orientation in the fixed ENU
frame. It retains the origin and frame identities, both timestamp arrays,
clock and receiver columns. The original geodetic batch remains available;
unchanged arrays share storage through read-only views. Velocity still uses the
reported measurement-local North/East/Up axes, and uncertainty remains the
reported marginal standard deviations. Neither is implicitly rotated or
expanded into a full covariance.

`pose_validity()` requires an accepted INS status and position type. Its defaults
accept only `INS_SOLUTION_GOOD` (3) and the same position-type set listed above
for GPS. This is conservative library policy, not a NovAtel requirement: the
[INS status table](https://docs.novatel.com/OEM7/Content/SPAN_Logs/INSATT.htm)
also describes navigation states such as high variance and navigation without
accepted updates. Callers may override either set with integer codes or EDIE's
`INSStatus` and `SolType` members. Empty sets qualify no rows. BESTPOS's separate
`SOL_COMPUTED` rule does not apply to INSPVAX.

Qualification works on geodetic and ENU batches and does not test geometry or
filter rows. Callers can also construct their own `pose_valid` declarations from
the retained receiver fields and uncertainty.

`world_frame` identifies the fixed ENU world frame defined by `origin`, and
`body_frame` identifies the moving frame whose pose is represented. Each pose is
`T_world_frame_from_body_frame`: multiplying a body-frame point by the pose maps
it into the world frame. These labels do not apply a transform between sensor
frames; they must identify the frames actually represented by the data. The
world identifier is stored in the generic trajectory's existing `frame` field.
`body_frame` is required in both `to_enu()` and `NovatelTrajectoryDecoder`;
the caller must identify the actual recorded moving frame.

`NovatelTrajectoryDecoder` requires a concrete origin and frame identifiers and
snapshots both accepted sets at construction. It composes the same qualification, ENU conversion
and generic reduction, without origin discovery or mutable read-dependent state.

To resolve an origin automatically, callers can examine bounded geodetic batches
before interval or clock-support selection:

```python
for measurements in source_batches:
    origin = measurements.first_enu_origin(position_valid=measurements.pose_validity())
    if origin is not None:
        break
else:
    raise ValueError("No qualified position can define the ENU origin")
```

`first_enu_origin()` returns the first declared position with finite in-range
latitude/longitude and finite ellipsoidal height, in source order; it requires
no usable attitude. An empty batch or a batch without candidates returns `None`
so the caller can continue. It does not choose a receiver-status policy itself,
read sources, apply clock mappings or change the batch. Use the same configured
qualification settings during origin resolution and trajectory decoding.

Resolve one origin for the intended recording/session scope, retain its
coordinates in output metadata, and reuse it across workers, batches and
intervals. Different recordings that must share a world frame need a shared
explicit origin. Source scanning, reopening/rewinding and the YAML choice of
explicit coordinates versus first-qualified-position resolution belong to the
caller; no YAML schema or recording I/O is added here.

`to_trajectory(pose_valid=...)` requires the ENU variant and an explicit Boolean `(N,)` array;
it combines that decision with `pose.geometry_valid` without dropping rows.
Invalid generic poses use zero-position/identity-quaternion placeholders,
while the INSPVAX batch stays unchanged. All-accepted geometry can share its
pose arrays with the generic trajectory. This keeps `EgoTrajectory` independent
of receiver-specific status codes.

`EgoTrajectory` retains `frame` and `body_frame`, but does not carry `EnuOrigin`.
Callers persisting or sharing trajectories must retain the association between
`frame` and its fixed ENU definition: the WGS-84 origin's latitude, longitude and
ellipsoidal height, with East/North/Up axes. Use `enu.pose.origin`, or the origin
supplied to `NovatelTrajectoryDecoder`, and preserve that definition across
episode splits. This association belongs in caller-owned output metadata; no
shared frame-definition attribute or persistence format is supplied here.
Consumers combining results must detect conflicting definitions for the same
frame identifier. Different ENU origins require an explicit coordinate transform
before positions can be compared in a common frame; relabeling does not transform
coordinates.

Existing clock mapping and nearest-pose sampling operate on the generic
trajectory after this explicit reduction;
source reads and batch conversions can retain the richer INSPVAX representation.
Direct clock mapping and generic sampling of INSPVAX batches are not implemented.

INSPVAX columns preserve their reported widths: position, velocity and attitude
use `float64`; undulation and standard deviations use `float32`; solution/position/
extended status and header milliseconds use `uint32`; GPS week and time since
update use `uint16`. Header-time status uses `int16` to retain the absent `-1`
sentinel. Sensor/alignment nanoseconds remain `int64`, and converted ENU pose
arrays use `float64`. Other message batches retain their existing dtype contracts.

## Timestamp and measurement preservation

Protocol batches expose integer `sensor_timestamps_ns` on the declared GPS-reference
clock, with its origin at GPS week zero. RAWIMUSX defaults to its body week/seconds;
BESTPOS, INSPVAX and TIME use header week/milliseconds. Original header `gps_week`
and `gps_milliseconds`, plus RAWIMUSX `body_gps_week` and `body_gps_seconds`, remain
unchanged and accessible independently of the selected time source.

`NovatelEdieDecoder(data_type=NovatelRawimusxData, ...)` supports the same
`sensor_timestamp_source="message_body"` default and explicit `"message_header"`
option as `NovatelImuDecoder`. For other message types, an explicit `message_body`
request raises; TIME's UTC calendar is not an alternative GPS-reference measurement timestamp.
Invalid selectors fail during construction. An invalid selected body time raises
without falling back to header time; explicit header selection can retain body
fields that cannot supply a usable nanosecond timestamp.

[NovAtel's SPAN documentation](https://docs.novatel.com/OEM7/Content/SPAN_Logs/OEM7_SPAN_Logs.htm)
identifies body time as when the enclosed measurements apply. Header-time meaning
can depend on log type and trigger; the two fields need not agree. Selecting one
is not clock conversion, and no start/end-of-interval adjustment is applied.

Source selection occurs before `Observation` emission, interval selection and
clock-map coverage checks. Batching uses the same source for sensor times;
ordinary reads initially use it for alignment too. Every batch carries `clock`,
inherited from the decoder's declared `sensor_timestamp_ns` axis. Representation
conversions preserve that clock and both timestamp arrays, including existing
alignment. Recorder arrival time remains in packet envelopes for packet copying;
it is not a measurement-batch column or a selectable measurement/alignment axis.
A short header has no recorded time-status byte; `header_time_status=-1`
expresses that absence rather than substituting EDIE's default status.

TIME records can construct an explicit GPS-reference-to-UTC `ClockMap` without
rewriting other measurements. Clock labels alone do not synchronize recordings.
Records selected by header-time policy, clock-model/UTC-status and finite-offset checks
must contain valid, representable UTC calendar values agreeing with corrected
header time within an inclusive 1 ms tolerance. Calendar validation uses NumPy
arrays without per-record Python date objects. Contradictory selected evidence,
explicit leap-second calendar values and UTC-offset discontinuities reject map
construction.

The mapping helper defaults to header statuses `FINE` (160),
`FINEBACKUPSTEERING` (170) and `FINESTEERING` (180). These are library defaults,
not a NovAtel requirement. Callers can supply an explicit set of integer byte
codes through `accepted_header_time_statuses`. Short headers have no status and
require `allow_missing_header_time_status=True`; an empty accepted set with that
option selects only short-header evidence. Codes are selected by membership,
not a numeric minimum. Excluded records remain in the batch but do not provide
clock correspondences. The remaining readings must meet the existing minimum
count and maximum-gap checks, and exclusions can reduce mapping support.
This header-status policy applies to TIME evidence. GPS, IMU and trajectory
validity flags describe the measurements and do not certify timestamp quality.

For a configured `novatel_time` mapping, decode a `NovatelTimeData` batch and
pass it to `build_clock_mappings()` in `evidence` under the configured `sensor`
name. [Configured clock maps](../guides/composable-sensors.md#clock-mapped-sensor-views)

Call `utc_clock_map()` directly to customize header qualification.

```python
mapping = time_records.utc_clock_map(
    source_clock=time_records.clock,
    accepted_header_time_statuses={100, 120, 160, 170, 180},
    allow_missing_header_time_status=False,
)
```

Position, status, uncertainty and count fields survive decoding without quality
filtering. Duplicate and decreasing timestamps retain source order. The GPS
view uses WGS-84 ellipsoidal altitude (MSL height plus undulation).

## IMU qualification and conversion

`imu_validity()` interprets receiver status separately from converting integer
counts into acceleration and angular velocity.

`NovatelImuValidity` is a small frozen group of read-only Boolean arrays:
`linear_acceleration_valid` and `angular_velocity_valid` have shape `(N, 3)`;
`temperature_valid` has shape `(N,)`, or is `None` when no supported temperature
representation is present. This group contains qualification, not measurements.
No receiver counts are copied or scaled by `imu_validity()`. It combines the
general `imu_info` error/encryption flags with model-specific status checks:

| Model | Status checks applied to motion measurements |
| --- | --- |
| G320N | Sensor failure invalidates all axes; each axis requires its new-data bit. |
| G370N | Sensor failure, runtime diagnostic abnormality or over-range invalidates all axes; each axis requires its new-data bit. |
| ADIS16488 | Alarm, SPI communication error, over-range, initial self-test failure, flash failure or processing overrun invalidates all axes; axis-specific self-test failures invalidate only the affected axis. |

The Epson checks follow the [RAWIMUSX status tables](https://docs.novatel.com/OEM7/Content/SPAN_Logs/RAWIMUSX.htm).
ADIS16488 follows Table 245 in the
[OEM7 manual v16](https://docs.novatel.com/OEM7/Content/PDFs/PreviousVersions/OEM7_Commands_Logs_Manual_v16.pdf#page=1021).
ADIS's aggregate alarm conservatively invalidates all axes because the recorded
flag does not identify the alarm's cause or affected axis. Its status has no
per-axis freshness indicators, so those masks cannot certify freshness. Reserved
bits and temperature words do not affect motion validity. Temperature conversion
remains limited to G320N.

`to_imu()` requires all three declaration keywords and exact Boolean shapes,
without coercion or broadcasting. It scales ADIS16488, G320N and G370N counts to
m/s² and rad/s, reorders the recorded Z/negative-Y/X columns into XYZ, and reverses
the encoded Y sign. G320N temperature becomes °C. It applies no spatial or clock
transform and does not reinterpret receiver status. Supplied declarations are
combined with numerical finiteness checks; a true declaration cannot make a
nonfinite measurement valid.

Both `to_imu()` and `NovatelImuDecoder` require a nonempty `axes_frame` identifying
the existing IMU XYZ basis. An optional `measurement_origin` identifies the frame
at whose origin the measurements apply; omit it when unknown. Both identifiers
are passed into `ImuData`, including empty batches. Assigning these labels does
not rotate vectors, relocate measurements or apply calibration between frames.

Batches containing G320N require `(N,)` temperature declarations, with other
models' absent temperatures remaining numerically invalid. Batches without
G320N require `temperature_valid=None`. Empty motion arrays retain `(0, 3)` shapes.

`NovatelImuDecoder` composes qualification and conversion automatically, retaining
the constructor-selected timestamp source. A lower-level sensor can compose the
same operations using `BatchConversionDecoder`. Direct conversion permits caller
qualification policies, while neither operation filters or sorts rows. Original
NovAtel counts and status remain accessible in the source batch; `ImuData` carries
scaled measurements and generic validity arrays. Both timestamp arrays and
`clock` are preserved, including already distinct alignment times.

Unknown models and encrypted records receive false qualification and remain
readable as protocol fields. Conversion still rejects unsupported scaling models
or any batch containing encrypted counts, even when the caller supplies true
declarations; decryption is not supported. No model-health bypass switches or
magnitude-based plausibility thresholds are added.

## Strict decoding and EDIE field definitions

Every packet must have a supported header, exactly the declared number of bytes,
a valid CRC and a representable header timestamp. CRC validation occurs before
message-type selection. Selected bodies must match the supported message size;
unselected bodies are not interpreted. Corrupt packets raise without recovery or
resynchronization. `NovatelCRCError` identifies CRC failures. `decode_packet()`
validates a packet and returns header fields and original body bytes without
requiring a known message definition. Packet copying retains original bytes;
it never decodes and re-encodes the payload.

EDIE's default Python views normalize unknown enum values and interpret the
BESTPOS station ID as a NUL-terminated string. Sensorlib creates an isolated
copy of EDIE's message definitions that exposes enum fields as unsigned integers
and station IDs as the existing four-byte array. Binary layouts remain defined
by EDIE. The built-in SDK database is unchanged. Per-thread SDK decoders reuse
this immutable database; measurement batches do not borrow mutable SDK buffers.
Long-header extension bytes count toward the recorded header length even when
the SDK reports the minimum header size.

Tests cover packet corruption, unknown codes, nonfinite fields, exact station
bytes, independent decoder use, bounded batches and explicit derived views.
The standalone wheel and native image smoke checks exercise both EDIE and the
sensorlib adapter using fixed synthetic packets.

## Optional provenance

Callers that choose to retain provenance can inspect the effective decoder
settings, including resolved defaults, through read-only properties:

| Decoder | Settings in addition to `time_axes` and `sensor_timestamp_source` |
| --- | --- |
| `NovatelEdieDecoder` | `data_type` |
| `NovatelGpsDecoder` | `accepted_position_types` |
| `NovatelImuDecoder` | `axes_frame`, `measurement_origin` |
| `NovatelTrajectoryDecoder` | `origin`, `world_frame`, `body_frame`, `accepted_ins_statuses`, `accepted_position_types` |

Policy sets are immutable `frozenset` values and the origin is a frozen
`EnuOrigin`. Inspecting settings does not read recordings or decode packets.
For a standalone sensorlib installation and a configured `NovatelTrajectoryDecoder`
named `decoder`, a caller could assemble optional output metadata:

```python
from dataclasses import asdict
from importlib.metadata import version

provenance = {
    "decoder": f"{type(decoder).__module__}.{type(decoder).__qualname__}",
    "packages": {
        "cosmos-curator-sensors": version("cosmos-curator-sensors"),
        "novatel-edie": version("novatel-edie"),
    },
    "settings": {
        "time_axes": dict(decoder.time_axes),
        "sensor_timestamp_source": decoder.sensor_timestamp_source,
        "origin": asdict(decoder.origin),
        "world_frame": decoder.world_frame,
        "body_frame": decoder.body_frame,
        "accepted_ins_statuses": sorted(decoder.accepted_ins_statuses),
        "accepted_position_types": sorted(decoder.accepted_position_types),
    },
}
```

For the full Curator distribution, record `version("cosmos_curator")` instead
of the standalone sensors distribution. Record the distribution supplying the
code in use; source checkouts or locally modified builds need additional source
or build identification for exact reproducibility. The consumer also owns input
identity, clock mappings, separately applied conversions and their policies.
These properties supply settings for optional provenance; they define no
persistence format, cache identity or automatic recording behavior.
