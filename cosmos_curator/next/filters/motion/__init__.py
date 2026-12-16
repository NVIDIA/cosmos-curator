# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU motion frame filter: its configuration and its runtime plugin.

``config`` is import-light and is what a host validates on the driver. ``plugin`` loads
NumPy and reads PyAV motion vectors, so import it only where frames are scored. This file
imports neither, so loading the configuration never pulls in the plugin.
"""
