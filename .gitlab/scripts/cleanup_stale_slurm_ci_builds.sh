#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
: "${NEMO_CI_PATH:?}" "${CI_PROJECT_ID:?}" "${CI_PROJECT_PATH:?}" "${CI_JOB_ID:?}"

builds_root="${NEMO_CI_PATH}/.config"
project_prefix="project-${CI_PROJECT_ID}-job-"

while IFS= read -r -d '' build_dir; do
    dir_name=${build_dir##*/}
    job_id=${dir_name##*-}
    [[ "${job_id}" != "${CI_JOB_ID}" ]] || continue
    if [[ "${dir_name}" == "${job_id}" ]]; then
        # Other projects share the legacy <job> layout. This project's checkout lives at
        # <job>/<runner>/<slot>/<namespace>/<project>/.git.
        checkouts=("${build_dir}"/*/*/"${CI_PROJECT_PATH}"/.git)
        [[ -d "${checkouts[0]}" ]] || continue
    fi
    # A partial deletion can remove .git and refresh the directory's mtime.
    # Mark eligible directories before deletion so the next job can resume immediately.
    pending_dir="${builds_root}/pruning-${project_prefix}${job_id}"
    [[ "${build_dir}" == "${pending_dir}" ]] || mv -T -- "${build_dir}" "${pending_dir}" || continue
    rm -rf -- "${pending_dir}" || true
done < <(find -H "${builds_root}" -mindepth 1 -maxdepth 1 -ignore_readdir_race -regextype posix-extended \
    -type d -uid "$(id -u)" \
    \( \( -regex ".*/(${project_prefix})?[0-9]+" -mtime +7 \) -o -regex ".*/pruning-${project_prefix}[0-9]+" \) -print0)
