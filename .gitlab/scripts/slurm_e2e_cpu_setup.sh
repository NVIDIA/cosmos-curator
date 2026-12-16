#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sourced inside the single-node batch allocation, before srun starts the container.
if [[ "${SLURM_JOB_CPUS_PER_NODE:-}" =~ ^[1-9][0-9]*$ ]]; then
  export SLURM_CPUS_PER_TASK="${SLURM_JOB_CPUS_PER_NODE}"
else
  export SLURM_CPUS_PER_TASK=8
  printf '%s\n' 'Warning: Slurm did not report a single-node CPU count. Falling back to 8 CPUs per task.' >&2
fi
