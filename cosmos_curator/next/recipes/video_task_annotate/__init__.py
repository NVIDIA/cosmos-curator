# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Curator Next video task annotation: describe tasks and record defects in clips.

This package defines the defect questions and their answer schema, renders the annotation prompt, and parses the
model's response into a task annotation. It declares the persisted result contract and derives a verdict at
selection time. The ``pipeline`` module runs annotation on a clip table.
"""
