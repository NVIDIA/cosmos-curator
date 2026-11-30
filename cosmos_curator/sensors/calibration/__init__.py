# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static calibration for decoded sensor batches.

Use `itar.read_itar_extrinsics` to read selected native NCore relationships.
Pass the resulting native NCore edge as `Sensor(extrinsics=...)`.
Sensors and batches can share the same edge. Treat it as read-only once attached.
The mounting maps source coordinates into the target frame. To apply it to a
decoded batch, use `rebase_trajectory` or `rotate_imu` from `application`.
For camera rays, pass the edge's matrix in native byte order to the NCore camera model.
"""
