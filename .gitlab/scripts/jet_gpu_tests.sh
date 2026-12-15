#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"

: "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT in the cluster profile}"
: "${SLURM_GPU_PARTITION:?Set SLURM_GPU_PARTITION in the cluster profile}"
: "${MODEL_DIR:?Set MODEL_DIR in the cluster profile}"

image="$(get_jet_test_image)"
setup_jet_enroot_config
model_cache="$(realpath -m -- "${SLURM_E2E_MODEL_CACHE_DIR:-${MODEL_DIR}/.ngc-cache}")"
model_view="$(mktemp -d "${CI_PROJECT_DIR}/.jet-gpu-models.XXXXXX")"
trap 'rm -rf -- "${model_view}" "${ENROOT_CONFIG_PATH}"' EXIT
read -r -a test_envs <<< "${GPU_TEST_ENVS:-default legacy-transformers}"
suite_args=()
for test_env in "${test_envs[@]}"; do
    suite_args+=(--suite "${test_env}")
done
(
    set +x
    source "${CI_PROJECT_DIR}/.gitlab/vault/vault-auth.sh"
    write_jet_enroot_credentials "${image%%/*}"
    # T5 encoder extraction needs the Torch installation in default.
    stage_env=model-download
    if [[ " ${test_envs[*]} " == *" default "* ]]; then
        stage_env=default
    fi
    stage_slurm_ngc_models "${stage_env}" "${model_cache}" "${model_view}" "${suite_args[@]}"
)

mounts=(
    "${CI_PROJECT_DIR}:/config/project"
    "${model_view}:/config/models"
    "${model_cache}:${model_cache}:ro"
    "${WORKSPACE_DIR}:/config/default_workspace"
    "${PIXI_CACHE_DIR}:/pixi-cache"
)
if [[ " ${test_envs[*]} " == *" default "* ]]; then
    # D3 and RTMDet do not have pinned NGC entries in Curator's registry.
    for model in vllm-sr/d3 rtmdet_m_coco; do
        if [[ ! -d "${MODEL_DIR}/${model}" ]]; then
            printf 'Pre-stage %s in %s before running the default GPU suite. It has no NGC registry entry.\n' \
                "${model}" "${MODEL_DIR}" >&2
            exit 1
        fi
        mkdir -p -- "${model_view}/$(dirname -- "${model}")"
        ln -s -- "/ci-prestaged-models/${model}" "${model_view}/${model}"
    done
    mounts+=("${MODEL_DIR}:/ci-prestaged-models:ro")
fi
if [[ -n "${DATA_DIR:-}" ]]; then
    mounts+=("${DATA_DIR}:/config/data")
fi
if [[ -n "${AWS_CREDS_PATH:-}" ]]; then
    mounts+=("${AWS_CREDS_PATH}:/dev/shm/s3_creds_file:ro")
fi
mounts_csv=$(IFS=,; printf '%s' "${mounts[*]}")

allocation=(
    --account="${SLURM_ACCOUNT}"
    --partition="${SLURM_GPU_PARTITION}"
    --nodes=1 --ntasks=1 --exclusive --time=02:00:00
    --gres="${JET_GPU_TEST_GRES:-gpu:8}"
    --job-name="cosmos_curator_jet_gpu.${CI_JOB_ID}"
)
if [[ -n "${SLURM_GPU_QOS:-}" ]]; then
    allocation+=(--qos="${SLURM_GPU_QOS}")
fi

unset CI_JOB_TOKEN JET_JWT_TOKEN VAULT_JWT_TOKEN
export LOCAL_DOCKER_ENV_VAR_NAME=1
export MODEL_WEIGHTS_PREFIX=/config/models
export PIXI_CACHE_DIR=/pixi-cache
export CONDA_OVERRIDE_CUDA=13.2.1

srun "${allocation[@]}" --container-writable \
    --container-image="${image/:5005\///}" \
    --container-mounts="${mounts_csv}" \
    /config/project/.gitlab/scripts/run_env_tests.sh \
    || (sleep 900 && false)
