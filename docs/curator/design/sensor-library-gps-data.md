# Sensor Library GPS Data Design

This note documents the research and implemented data model for the first
generic GPS/GNSS data structure in the Cosmos Curator Sensor Library. The
implementation is `GpsData` under `cosmos_curator/core/sensors/data/`.
This note does not define `GpsSensor`, GPS/GNSS parsing, map projection,
localization fusion, filtering, or coordinate transforms.

## Recommendation

GNSS means Global Navigation Satellite System, the broader category of
satellite-positioning systems that includes GPS, Galileo, GLONASS, BeiDou, and
others. GPS is one GNSS constellation, but this design uses `GpsData` for
consistency with the existing Sensor Library terminology.

WGS-84 is the global geodetic coordinate reference system commonly used by GPS
receivers. In this note, WGS-84 coordinates mean latitude, longitude, and
ellipsoid altitude rather than a local projected map coordinate or vehicle
frame.

In GPS/GNSS terminology, a fix is the receiver's computed position solution at
one point in time. A fix can include latitude, longitude, altitude, timestamp,
status/type, and optional accuracy metadata.

`GpsData` is a structure-of-arrays batch of GPS/GNSS fix rows. Each row
represents one decoded or aligned fix sample and satisfies the existing
`SensorData` protocol:

- `align_timestamps_ns` is the reference timeline requested from the
  `SamplingGrid`.
- `sensor_timestamps_ns` is the source GPS/GNSS fix timestamp selected for
  each row.
- scalar payloads use shape `(N,)`.
- optional vector payloads use shape `(N, 3)`.
- optional covariance payloads use shape `(N, 3, 3)`.

The first generic structure uses the existing Sensor Library name
`GpsData`, even though the payload may represent any GNSS source. This keeps
the public API consistent with current Sensor Library examples while the
documentation can state that the coordinate fields represent GNSS fixes.

`GpsData` represents point fix samples, not windows or fused trajectories.
It can represent decoded source fixes when the reference grid is the GPS/GNSS
receiver's own timestamp stream
(`align_timestamps_ns == sensor_timestamps_ns`) and aligned fix rows when a GPS
sensor samples onto a camera, lidar, or arbitrary reference grid.

## Existing Sensor Library Conventions

The current Sensor Library establishes these conventions:

- `SensorData` requires `align_timestamps_ns` and `sensor_timestamps_ns`
  ([SensorData](#ref-sensor-data)).
- `AlignedFrame` requires every payload's `align_timestamps_ns` to exactly
  match the frame's reference timeline
  ([AlignedFrame](#ref-aligned-frame)).
- `CameraData` and `VideoIndex` use attrs classes, structure-of-arrays layout,
  read-only NumPy views, and explicit shape/dtype validators
  ([CameraData](#ref-camera-data), [VideoIndex](#ref-video-index)).
- public timestamp arrays use `np.int64` nanoseconds.
- boolean masks use `np.bool_`.

`GpsData` follows these conventions rather than introducing a separate
GPS-specific batch model.

## Reference Models Reviewed

### ROS NavSatFix and NavSatStatus

ROS `sensor_msgs/NavSatFix` models a GNSS fix in WGS-84 coordinates with
latitude, longitude, altitude, and an ENU position covariance matrix
([ROS NavSatFix](#ref-ros-navsat-fix)). ROS `NavSatStatus` separates fix status
from GNSS service bitmasks, with a fix considered valid when status is at least
`STATUS_FIX` ([ROS NavSatStatus](#ref-ros-navsat-status)).

This supports standardizing the required position fields as WGS-84 geodetic
coordinates and representing position uncertainty as optional ENU covariance.
ROS allows NaN altitude when unavailable, but Sensor Library data structures
should prefer explicit validity/status fields over NaN sentinels.

### PX4 SensorGps

PX4 `SensorGps` uses WGS-84 latitude and longitude, MSL and ellipsoid
altitudes, fix type, horizontal/vertical accuracy, HDOP/VDOP, ground speed,
NED velocity, course over ground, UTC time, satellite count, and receiver
health metadata such as jamming/spoofing/authentication state
([PX4 SensorGps](#ref-px4-sensor-gps)).

This supports including a small set of generic optional fields for velocity,
accuracy, dilution of precision, UTC time, and satellite count, while keeping
receiver health, RTCM, jamming, spoofing, authentication, and antenna-offset
details parser-specific until a downstream consumer needs compatible semantics.

## Implemented `GpsData`

```python
class GpsFixType(enum.IntEnum):
    NO_FIX_OR_UNKNOWN = 0
    FIX_2D = 2
    FIX_3D = 3
    DIFFERENTIAL = 4
    RTK_FLOAT = 5
    RTK_FIXED = 6
    EXTRAPOLATED = 8


@attrs.define(hash=False, frozen=True)
class GpsData:
    __hash__ = None

    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    latitude_deg: npt.NDArray[np.float64]
    longitude_deg: npt.NDArray[np.float64]
    altitude_m: npt.NDArray[np.float64]
    position_valid: npt.NDArray[np.bool_]

    position_covariance_enu_m2: npt.NDArray[np.float64] | None = None
    velocity_enu_m_s: npt.NDArray[np.float64] | None = None
    velocity_valid: npt.NDArray[np.bool_] | None = None

    fix_type: npt.NDArray[np.uint8] | None = None
    satellites_used: npt.NDArray[np.uint32] | None = None
    satellites_used_valid: npt.NDArray[np.bool_] | None = None
    horizontal_accuracy_m: npt.NDArray[np.float64] | None = None
    horizontal_accuracy_m_valid: npt.NDArray[np.bool_] | None = None
    vertical_accuracy_m: npt.NDArray[np.float64] | None = None
    vertical_accuracy_m_valid: npt.NDArray[np.bool_] | None = None
    hdop: npt.NDArray[np.float64] | None = None
    hdop_valid: npt.NDArray[np.bool_] | None = None
    vdop: npt.NDArray[np.float64] | None = None
    vdop_valid: npt.NDArray[np.bool_] | None = None
    pdop: npt.NDArray[np.float64] | None = None
    pdop_valid: npt.NDArray[np.bool_] | None = None

    host_timestamps_ns: npt.NDArray[np.int64] | None = None
    log_times_ns: npt.NDArray[np.int64] | None = None
    utc_timestamps_ns: npt.NDArray[np.int64] | None = None
    sequence_counter: npt.NDArray[np.uint64] | None = None
    source_bracket_timestamps_ns: npt.NDArray[np.int64] | None = None
```

### Required Fields

| Field | dtype | shape | unit | Notes |
| --- | --- | --- | --- | --- |
| `align_timestamps_ns` | `np.int64` | `(N,)` | ns | The clock rows are aligned on: the recorded fix time in a source batch, or the requested `SamplingGrid` time in an aligned batch. Kept as recorded; alignment requires a strictly increasing source and checks that itself. |
| `sensor_timestamps_ns` | `np.int64` | `(N,)` | ns | Source GPS/GNSS fix timestamps selected for each row; may differ from alignment times and may repeat under supersampling. |
| `latitude_deg` | `np.float64` | `(N,)` | deg | WGS-84 latitude, positive north. |
| `longitude_deg` | `np.float64` | `(N,)` | deg | WGS-84 longitude, positive east. |
| `altitude_m` | `np.float64` | `(N,)` | m | Altitude above the WGS-84 ellipsoid. Parsers that only have MSL altitude should document the source and either convert or defer the field until conversion is available. |
| `position_valid` | `np.bool_` | `(N, 3)` | unitless | Per-axis validity for latitude, longitude, and altitude. No-fix rows can be represented without NaN payloads by setting the relevant axes false. |

### Optional Generic Fields

| Field | dtype | shape | unit | Notes |
| --- | --- | --- | --- | --- |
| `position_covariance_enu_m2` | `np.float64` | `(N, 3, 3)` | m^2 | Optional position covariance in local ENU order, matching ROS `NavSatFix` covariance semantics. |
| `velocity_enu_m_s` | `np.float64` | `(N, 3)` | m/s | Optional velocity in local ENU order. Parsers with NED velocity should convert N/E/D to E/N/U. |
| `velocity_valid` | `np.bool_` | `(N, 3)` | unitless | Optional per-axis velocity validity mask. |
| `fix_type` | `np.uint8` | `(N,)` | unitless | Optional normalized `GpsFixType` value. `GpsFixType` is PX4-inspired but not source-native: `0` no fix or unknown, `2` 2D fix, `3` 3D fix, `4` differential, `5` RTK float, `6` RTK fixed, `8` extrapolated. Parser adapters should map source-specific status values into this enum or leave the field `None`. |
| `satellites_used` / `satellites_used_valid` | `np.uint32` / `np.bool_` | `(N,)` | count / unitless | Optional number of satellites used by the fix plus per-row validity. Provide both arrays or neither. |
| `horizontal_accuracy_m` / `horizontal_accuracy_m_valid` | `np.float64` / `np.bool_` | `(N,)` | m / unitless | Optional horizontal position accuracy estimate plus per-row validity. Provide both arrays or neither. |
| `vertical_accuracy_m` / `vertical_accuracy_m_valid` | `np.float64` / `np.bool_` | `(N,)` | m / unitless | Optional vertical position accuracy estimate plus per-row validity. Provide both arrays or neither. |
| `hdop` / `hdop_valid` | `np.float64` / `np.bool_` | `(N,)` | unitless | Optional horizontal dilution of precision plus per-row validity. Provide both arrays or neither. |
| `vdop` / `vdop_valid` | `np.float64` / `np.bool_` | `(N,)` | unitless | Optional vertical dilution of precision plus per-row validity. Provide both arrays or neither. |
| `pdop` / `pdop_valid` | `np.float64` / `np.bool_` | `(N,)` | unitless | Optional position dilution of precision plus per-row validity. Provide both arrays or neither. |
| `host_timestamps_ns` | `np.int64` | `(N,)` | ns | Optional host/container receive timestamps, distinct from source measurement timestamps. |
| `log_times_ns` | `np.int64` | `(N,)` | ns | Optional MCAP `log_time` of each source message. `GpsSensor` fills it on every read; nearest alignment carries the selected fix's value and interpolation leaves it `None`. |
| `utc_timestamps_ns` | `np.int64` | `(N,)` | ns | Optional UTC timestamp reported by the receiver, converted to nanoseconds when available. |
| `sequence_counter` | `np.uint64` | `(N,)` | unitless | Optional source sequence counter when available. |
| `source_bracket_timestamps_ns` | `np.int64` | `(N, 2)` | ns | Optional provenance for derived interpolation rows: canonical lower and upper source times. The left time must be less than or equal to the right time, and the pair must contain the row's `align_timestamps_ns` value. Both columns hold the same time for an exact source match. Nearest and raw source rows set this to `None`. |

## Timestamp Semantics

`align_timestamps_ns` is the reference timeline requested by the
`SamplingGrid`. It is the timestamp downstream aligned-frame consumers use to
compare rows across sensors.

`sensor_timestamps_ns` is the selected source fix timestamp for each output
row. If a source exposes multiple timestamp concepts, parsers should map the
timestamp used for alignment to `sensor_timestamps_ns` and document its source
meaning.

The pure GPS alignment utilities use `align_timestamps_ns` as the source and
request timeline. Callers populate it with mapper-produced alignment timestamps,
and provide requested timestamps in that same clock. Nearest output retains the
selected source `sensor_timestamps_ns`; derived interpolation output uses the
requested time in both timestamp arrays and records its support times in
`source_bracket_timestamps_ns`. The splitter decodes a session's fixes once and
aligns every clip's grid against all of them, rather than against a clip-local
subset, so a fix near a clip boundary is available to a row on either side of
it. `GPS_MISSING_BRACKET` is now raised only when a request falls outside the
session's fixes entirely; GPS interpolation never extrapolates across missing
support.

Because alignment sees the whole session, a nearest `sensor_timestamps_ns`
value can fall outside the clip span it was requested for, so it records true
source provenance rather than a span-bounded value.

`host_timestamps_ns` is optional receive-time metadata. A parser should
populate it from the source's receive-time timestamp when the source exposes
one. It should not replace `sensor_timestamps_ns` for alignment unless a
parser explicitly documents that the source has no better measurement
timestamp.

`utc_timestamps_ns` is optional GNSS/receiver UTC time. It should be present
only when the source provides a meaningful UTC timestamp. PX4 documents `0` as
unavailable for `time_utc_usec`; a parser should represent unavailable UTC time
with `None` for the whole batch or a parser-specific validity mask rather than
using `0` as a generic timestamp sentinel.

## Coordinate Frames

The required position fields are WGS-84 geodetic coordinates:

- `latitude_deg`: degrees north of the equator
- `longitude_deg`: degrees east of the prime meridian
- `altitude_m`: meters above the WGS-84 ellipsoid

Optional `position_covariance_enu_m2` and `velocity_enu_m_s` use local ENU
axis order at the reported position: east, north, up. `GpsData` should not
silently project to ENU/ECEF positions, transform into a vehicle frame, or fuse
GPS/GNSS with IMU/odometry. Those outputs should be separate localization data
structures.

## Validity and Status

Use explicit validity arrays and normalized status fields instead of NaN
sentinels for generic validity. Downstream code should use `position_valid`,
`velocity_valid`, and `fix_type` when deciding whether a row or axis is usable.

In the [composable `GpsData`](../../../cosmos_curator/sensors/data/gps.py),
`velocity_enu_m_s` and `velocity_valid` must both be absent (`None`) or both
be present, including for empty batches. Providing either field alone raises
`ValueError`. The legacy class accepts the two fields independently.

`satellites_used`, `horizontal_accuracy_m`, `vertical_accuracy_m`, `hdop`,
`vdop`, and `pdop` each pair with a `*_valid` mask: a parser must provide both
the value array and its validity array, or omit both.

`GpsData` validates structure only: dtypes, shapes, one row count across every
array, value/validity pairing, and that interpolation brackets contain their
row's timestamp. It keeps values exactly as recorded, so a batch can hold
timestamps that repeat or step backwards, non-finite or out-of-range positions
marked valid, negative DOP or accuracy, unknown fix types, or a non-PSD
covariance. The data-integrity pipeline measures those defects, and each
consumer checks only what it relies on: alignment requires strictly increasing
`align_timestamps_ns`, and interpolation also requires support positions that
are marked valid, finite, and within latitude/longitude range. `GpsSensor.iter_recorded()` reads a topic in written order for
consumers that judge the data; `read_all()` and `sample()` serve consumers
that align it.

Keep these source-specific values out of the required `GpsData` core unless a
consumer needs compatible cross-source semantics:

- source-specific GNSS mode, timestamp quality, and per-signal validity details
- ROS GNSS service bitmasks
- PX4 jamming, spoofing, authentication, RTCM, receiver system error, and
  antenna-offset fields
- raw receiver bytes, NMEA sentences, CAN packets, MCAP payloads, or vendor log
  records

## Validation Constraints

`GpsData` enforces structure only (see Validity and Status): the constraints
below are dtypes, shapes, a shared row count, and value/validity pairing.
Physical ranges and ordering are documented as meaning, not enforced: a field
"in `[-90.0, 90.0]`" says what a good value is, and the data-integrity pipeline
measures rows that fall outside it. Timestamps are `np.int64`, shape `(N,)`,
with no ordering rule at construction.

| Field | Constraint |
| --- | --- |
| all payload arrays | Same leading length `N` as `align_timestamps_ns`. |
| `latitude_deg` | `np.float64`, shape `(N,)`; good values are finite and in `[-90.0, 90.0]`. |
| `longitude_deg` | `np.float64`, shape `(N,)`; good values are finite and in `[-180.0, 180.0]`. |
| `altitude_m` | `np.float64`, shape `(N,)`; no generic min/max. |
| `position_valid` | `np.bool_`, shape `(N, 3)`. |
| `position_covariance_enu_m2` | Optional `np.float64`, shape `(N, 3, 3)`; a good covariance is finite and symmetric positive semidefinite. |
| `velocity_enu_m_s` | Optional `np.float64`, shape `(N, 3)`; no generic min/max. |
| `velocity_valid` | Optional `np.bool_`, shape `(N, 3)`. |
| `fix_type` | Optional `np.uint8`, shape `(N,)`; parsers should write `GpsFixType` values. |
| `satellites_used` / `satellites_used_valid` | Optional paired `np.uint32` and `np.bool_` arrays, shape `(N,)`; provide both or neither; no generic upper bound beyond dtype. |
| `horizontal_accuracy_m` / `horizontal_accuracy_m_valid` | Optional paired `np.float64` and `np.bool_` arrays, shape `(N,)`; provide both or neither; good values are finite and nonnegative. |
| `vertical_accuracy_m` / `vertical_accuracy_m_valid` | Optional paired `np.float64` and `np.bool_` arrays, shape `(N,)`; provide both or neither; good values are finite and nonnegative. |
| `hdop` / `hdop_valid` | Optional paired `np.float64` and `np.bool_` arrays, shape `(N,)`; provide both or neither; good values are finite and nonnegative. |
| `vdop` / `vdop_valid` | Optional paired `np.float64` and `np.bool_` arrays, shape `(N,)`; provide both or neither; good values are finite and nonnegative. |
| `pdop` / `pdop_valid` | Optional paired `np.float64` and `np.bool_` arrays, shape `(N,)`; provide both or neither; good values are finite and nonnegative. |
| `host_timestamps_ns` | Optional `np.int64`, shape `(N,)`. |
| `log_times_ns` | Optional `np.int64`, shape `(N,)`; no ordering rule. |
| `utc_timestamps_ns` | Optional `np.int64`, shape `(N,)`; unavailable source sentinels should be normalized at parser boundaries. |
| `sequence_counter` | Optional `np.uint64`, shape `(N,)`; no generic monotonicity rule because wrap, gaps, and reset behavior are source-specific. |

## Related Structures

Do not add a separate undecoded GPS/GNSS payload type immediately. If one is
needed later, avoid names such as `RawGpsData` because "raw" is ambiguous. A
more precise future name would be something like `UndecodedGpsPayload`: NMEA
sentences, vendor binary messages, CAN packets, MCAP message payloads, or
similar source payloads that have not yet been parsed into SI-unit GPS/GNSS
measurements.

Consider separate localization or trajectory structures only when a consumer
needs map-projected positions, ECEF/ENU position series, filtered/fused
vehicle poses, or GPS+IMU odometry. Those have different frame, covariance,
and filtering semantics than GPS/GNSS fix rows.

## Phase-1 Answers

1. The first structure should represent decoded source fixes and aligned fix
   rows using the same `GpsData` type. It should not represent raw receiver
   bytes or fused localization.
2. Public alignment timestamps should remain `np.int64` nanoseconds:
   `align_timestamps_ns` and `sensor_timestamps_ns` are required;
   `host_timestamps_ns` and `utc_timestamps_ns` are optional.
3. Required physical fields should be WGS-84 latitude, longitude, altitude, and
   explicit position validity.
4. Optional generic fields should cover covariance, velocity, fix type,
   satellites used, accuracy, DOP, host/UTC timestamps, and sequence counters.
5. Units should be degrees for latitude/longitude, meters for altitude and
   accuracy, meters per second for velocity, nanoseconds for public timestamps,
   and unitless DOP/status/count values.
6. `GpsData` should document WGS-84 geodetic coordinates and optional local ENU
   covariance/velocity. It should not silently project or transform frames.
7. Batch shapes should use `(N,)` scalar arrays, `(N, 3)` axis vectors/masks,
   and `(N, 3, 3)` covariance arrays.
8. Validity should use explicit boolean masks and optional normalized status
   arrays instead of NaNs.
9. Construction-time validation covers dtype, shape, value/validity pairing,
   bracket provenance, read-only views, and shared leading batch length.
   Finite values, latitude/longitude ranges, nonnegative accuracy/DOP,
   covariance symmetry and positive semidefiniteness, fix-type values, and
   timestamp ordering were originally checked here too; they moved to the
   data-integrity pipeline and to the consumers that rely on them (see
   Validity and Status).

## References

- <a id="ref-sensor-data"></a>`SensorData` protocol:
  `cosmos_curator/core/sensors/data/sensor_data.py`
- <a id="ref-aligned-frame"></a>`AlignedFrame`:
  `cosmos_curator/core/sensors/data/aligned_frame.py`
- <a id="ref-camera-data"></a>`CameraData`:
  `cosmos_curator/core/sensors/data/camera_data.py`
- <a id="ref-video-index"></a>`VideoIndex`:
  `cosmos_curator/core/sensors/data/video.py`
- <a id="ref-validation-helpers"></a>Sensor validation helpers:
  `cosmos_curator/core/sensors/utils/validation.py`
- <a id="ref-ros-navsat-fix"></a>ROS 2 Jazzy `sensor_msgs/msg/NavSatFix`:
  <https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/NavSatFix.html>
- <a id="ref-ros-navsat-status"></a>ROS 2 Jazzy
  `sensor_msgs/msg/NavSatStatus`:
  <https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/NavSatStatus.html>
- <a id="ref-px4-sensor-gps"></a>PX4 `SensorGps`:
  <https://docs.px4.io/main/en/msg_docs/SensorGps>
