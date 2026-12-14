# LiDAR Motion Compensation

Use `cosmos_curator.sensors.transforms` to place points in a fixed world
frame or express them in the LiDAR frame at a chosen reference time.
Supply an `EgoTrajectory` and static nCore pose edges that map each sensor and
the trajectory body into the same rig frame. Pass edges from `read_itar_extrinsics`
or another calibration reader. The LiDAR edge's source frame must match the
coordinates of the decoded points.

## Clock and frame inputs

`LidarData.points_timestamps_ns` contains the decoder's device-derived
per-point times. Explicitly map those times from `LidarData.clock` into
`EgoTrajectory.clock` before passing them to either transform. For a
measured `ClockMap` or `ClockMapChain`, check that its endpoints match
those clocks.
Choose the reference time on the trajectory clock as well.
See [Sensor Library LiDAR Data Design](sensor-library-lidar-data.md).

World transforms require finite XYZ. A `LidarData` batch can carry nonfinite
XYZ in points marked invalid. Apply `points_validity` to both arrays before
mapping the remaining point times so each XYZ row keeps its own time:

```python
points_xyz = lidar.points_xyz
points_timestamps_ns = lidar.points_timestamps_ns
valid_points = lidar.points_validity
if valid_points is not None:
    points_xyz = points_xyz[valid_points]
    points_timestamps_ns = points_timestamps_ns[valid_points]
mapped_points_timestamps_ns = clock_map.map(points_timestamps_ns)
```

- For world coordinates, call `prepare_pose_graph` with the trajectory, `sensor_edges`,
  and the `trajectory_to_rig` edge. Reuse the returned `PreparedPoseGraph` across
  batches in `transform_points_to_world`. Pass the filtered XYZ and mapped point
  times with the LiDAR edge's `source_node` as `source_frame` and the mapping's
  target clock as `point_clock`. The prepared graph carries `trajectory.frame`,
  the trajectory clock, and inclusive `valid_pose_time_bounds_ns` derived from
  the first and last valid `sensor_timestamps_ns`.
- For the reference-time LiDAR frame, call `motion_compensate_lidar_points`
  with the mapped point times, the trajectory, the `lidar_to_rig` and `trajectory_to_rig`
  edges, and `reference_timestamp_ns`.

At least two valid trajectory poses are required for interpolation.
The helpers check original nanosecond query times against the valid pose
range before converting to nCore microseconds relative to a shared origin.

## Notation

`(dest_frame)_T_(source_frame)` names a transform from the source frame to
the destination frame. The vehicle frame `v` is the trajectory body.
The LiDAR-to-vehicle transform is `(rig_T_v)^-1 * rig_T_l`.

| Symbol | Meaning |
| --- | --- |
| `t` | A device-derived per-point time mapped into the trajectory clock. |
| `t0` | The chosen reference time in the trajectory clock. |
| `w_T_vt` | Vehicle-to-world transform at time `t` (ego pose at `t`). |
| `w_T_v0` | Vehicle-to-world transform at time `t0` (ego pose at `t0`). |
| `v_T_l` | LiDAR-to-vehicle transform (extrinsics / calibration). |
| `P_l_t` | LiDAR points in the LiDAR frame at time `t`. |
| `P_w_t` | LiDAR points in the world frame at time `t`. |

## Problem

Projecting points into the world frame for visualization is direct:

```
P_w_t = w_T_vt * v_T_l * P_l_t
```

But for labelling we want points relative to ego at `t0`, not `t`:

```
P_v0_t = v0_T_l(t) * P_l_t
```

## Deriving the transform

What we know:

- `w_T_v0` — ego pose at `t0` (invertible to `v0_T_w`).
- `w_T_vt` — ego pose at `t`. nCore interpolates between valid
  `EgoTrajectory` samples at `sensor_timestamps_ns`.
- `v_T_l` — LiDAR extrinsics.

What we want: take a point straight from the LiDAR frame at time `t` to
the ego frame at `t0`, by first moving it into the vehicle frame at `t`
(`v_T_l`), then from the vehicle frame at `t` to the vehicle frame at `t0`
(`v0_T_vt`):

```
P_v0_t = v0_T_vt * v_T_l * P_l_t
```

`v0_T_vt` is the transform from ego pose at `t` to ego pose at `t0`:

```
v0_T_vt = v0_T_w * w_T_vt
```

We don't have `v0_T_w` directly, but we have its inverse, `w_T_v0`:

```
v0_T_w = (w_T_v0)^-1
```

## Result

```
v0_T_l(t) = (w_T_v0)^-1 * w_T_vt * v_T_l
P_v0_t = v0_T_l(t) * P_l_t
```

`w_T_vt` varies with the mapped per-point time. `w_T_v0` and `v_T_l` are
fixed for a given batch. The motion compensation API expresses the result
in the LiDAR frame at `t0` by applying the vehicle-to-LiDAR transform `(v_T_l)^-1`
to `P_v0_t`.
