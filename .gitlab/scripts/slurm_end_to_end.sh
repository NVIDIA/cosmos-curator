#!/usr/bin/env bash
# Run end-to-end pipelines on SLURM cluster

set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"

jet_submit_args=()
monitor_attempts=120
if [[ "${SLURM_E2E_USE_JET:-0}" == "1" ]]; then
  FULL_IMAGE="$(get_jet_test_image)"
  : "${SLURM_GPU_PARTITION:?Set SLURM_GPU_PARTITION in the cluster profile}"
  : "${MODEL_DIR:?Set MODEL_DIR in the cluster profile}"
  SLURM_E2E_MODEL_CACHE_DIR="${SLURM_E2E_MODEL_CACHE_DIR:-${MODEL_DIR}/.ngc-cache}"
  SLIM_PIXI_CACHE_DIR="${PIXI_CACHE_DIR}"
  SLURM_LOGIN_NODE=localhost
  SLURM_PARTITION="${SLURM_GPU_PARTITION}"
  SLURM_GRES="${JET_GPU_TEST_GRES:-gpu:8}"
  jet_submit_args+=(--workspace-path "${WORKSPACE_DIR}" --cache-path "${CURATOR_PACKAGE_CACHE_DIR}" --no-mount-s3-creds)
  jet_submit_args+=(--host-setup-script "${CI_PROJECT_DIR}/.gitlab/scripts/slurm_e2e_cpu_setup.sh")
  if [[ -n "${SLURM_GPU_QOS:-}" ]]; then
    jet_submit_args+=(--qos "${SLURM_GPU_QOS}")
  fi
  setup_jet_enroot_credentials "${FULL_IMAGE%%/*}"
  unset VAULT_JWT_TOKEN
  : "${AWS_CONFIG_FILE_CONTENTS:?Vault did not provide the S3 credentials}"
  AWS_CREDS_PATH="${ENROOT_CONFIG_PATH}/s3_creds"
  (umask 077; setup_s3_credentials "${AWS_CREDS_PATH}")
  monitor_attempts=185 # Allow time to queue before the two-hour allocation.
  SLURM_E2E_OUTPUT_PREFIX="${S3_OUTPUT_PATH}/cosmos-curator-jet-slurm/${CI_JOB_ID}"
else
  FULL_IMAGE="${CURATOR_SLIM_IMAGE}:$(get_image_tag)"
  mkdir -p "${ENROOT_CONFIG_PATH}"
  echo "machine ${CI_REGISTRY/:5005/} login gitlab-ci-token password ${CI_JOB_TOKEN}" > "${ENROOT_CONFIG_PATH}/.credentials"
  DATA_DIR=/lustre/fsw/coreai_dlalgo_ci/datasets/nemo_curator/video
  MODEL_DIR=/lustre/fsw/coreai_dlalgo_ci/nemo_video_curator/models
  AWS_CREDS_PATH=/lustre/fsw/coreai_dlalgo_ci/datasets/nemo_curator/video/awscreds
  SLIM_PIXI_CACHE_DIR=${SLURM_E2E_PIXI_CACHE_DIR:-/lustre/fsw/coreai_dlalgo_ci/nemo_video_curator/pixi/cache}
  SLURM_E2E_OUTPUT_PREFIX="${S3_OUTPUT_PATH}/cosmos-curator-slurm"
  if [[ ! -e "${AWS_CREDS_PATH}" ]]; then
    echo "AWS credentials file not found at ${AWS_CREDS_PATH}" >&2
    exit 1
  fi
fi
BUILD_IMAGE_NAME_SBATCH="${FULL_IMAGE/:5005\///}"

model_mounts=()
if [[ "${SLURM_E2E_USE_JET:-0}" == "1" ]]; then
  model_cache="$(realpath -m -- "${SLURM_E2E_MODEL_CACHE_DIR}")"
  model_setup_dir="$(mktemp -d "${CI_PROJECT_DIR}/.slurm-e2e-models.XXXXXX")"
  trap 'stop_slurm_log_tail; rm -rf -- "${model_setup_dir}" "${ENROOT_CONFIG_PATH}"' EXIT
  MODEL_DIR="${model_setup_dir}/models"
  # T5 encoder extraction needs Torch on a cold cache.
  stage_slurm_ngc_models default "${model_cache}" "${MODEL_DIR}" --suite slurm-e2e
  # Keep the stager's absolute symlinks valid inside Pyxis.
  model_mounts+=("${model_cache}:${model_cache}:ro")
fi
MOUNTS=(
  "${MODEL_DIR}:/config/models"
  "${AWS_CREDS_PATH}:/creds/s3_creds"
  "${CI_PROJECT_DIR}:/config/project"
  "${SLIM_PIXI_CACHE_DIR}:/pixi-cache"
  "${model_mounts[@]}"
)
if [[ -n "${DATA_DIR:-}" ]]; then
  MOUNTS+=("${DATA_DIR}:/config/data")
fi
MOUNTS_STR=$(IFS=, ; echo "${MOUNTS[*]}")

LOG_DIR="${CI_PROJECT_DIR}/slurm_logs"
REMOTE_FILES_DIR="${CI_PROJECT_DIR}/slurm_remote_files"
mkdir -p "${LOG_DIR}" "${REMOTE_FILES_DIR}"

export ENROOT_CONFIG_PATH
export SLURM_LOG_DIR="${LOG_DIR}"

SLURM_E2E_OUTPUT_CLIP_PATH="${SLURM_E2E_OUTPUT_PREFIX}/raw_clips"
SLURM_E2E_OUTPUT_DEDUP_PATH="${SLURM_E2E_OUTPUT_PREFIX}/dedup_results"
SLURM_E2E_OUTPUT_DATASET_PATH="${SLURM_E2E_OUTPUT_PREFIX}/datasets"
SLURM_E2E_RUN_LANCE="${SLURM_E2E_RUN_LANCE:-1}"
SLURM_E2E_OUTPUT_CLIP_LANCE_PATH="${SLURM_E2E_OUTPUT_PREFIX}/raw_clips_lance"
SLURM_E2E_OUTPUT_DATASET_LANCE_PATH="${SLURM_E2E_OUTPUT_PREFIX}/datasets_lance"

CONTAINER_ENV=(
  "AWS_SHARED_CREDENTIALS_FILE=/creds/s3_creds"
  "AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION}"
  "MODEL_WEIGHTS_PREFIX=/config/models"
  "S3_INPUT_VIDEO_PATH=${S3_INPUT_VIDEO_PATH}"
  "SLURM_E2E_S3_PROFILE_NAME=${SLURM_E2E_S3_PROFILE_NAME:-default}"
  "SLURM_E2E_OUTPUT_CLIP_PATH=${SLURM_E2E_OUTPUT_CLIP_PATH}"
  "SLURM_E2E_OUTPUT_DEDUP_PATH=${SLURM_E2E_OUTPUT_DEDUP_PATH}"
  "SLURM_E2E_OUTPUT_DATASET_PATH=${SLURM_E2E_OUTPUT_DATASET_PATH}"
  "SLURM_E2E_RUN_LANCE=${SLURM_E2E_RUN_LANCE}"
  "SLURM_E2E_OUTPUT_CLIP_LANCE_PATH=${SLURM_E2E_OUTPUT_CLIP_LANCE_PATH}"
  "SLURM_E2E_OUTPUT_DATASET_LANCE_PATH=${SLURM_E2E_OUTPUT_DATASET_LANCE_PATH}"
  "PIXI_CACHE_DIR=/pixi-cache"
  "PIXI_CACHE_REPODATA_DIR=/config/project/.pixi/cache/repodata"
  "PIXI_CACHE_PYPI_MAPPING_DIR=/config/project/.pixi/cache/conda-pypi-mapping"
  "CONDA_OVERRIDE_CUDA=13.2.1"
)
CONTAINER_ENV_STR=$(IFS=, ; echo "${CONTAINER_ENV[*]}")

LOGIN_NODE="${SLURM_LOGIN_NODE:-$(hostname -f)}"
JOB_NAME="${SLURM_ACCOUNT}-cosmos_curator_e2e.${CI_JOB_ID}"

submit_cmd=(
  cosmos-curator slurm submit
  --login-node "${LOGIN_NODE}"
  --account "${SLURM_ACCOUNT}"
  --partition "${SLURM_PARTITION}"
  --remote-files-path "${REMOTE_FILES_DIR}"
  --container-image "${BUILD_IMAGE_NAME_SBATCH}"
  --container-mounts "${MOUNTS_STR}"
  --environment "${CONTAINER_ENV_STR}"
  # Driver/stages, cuML dedup, InternVideo2 embeddings, and the model-download Ray actor.
  --pixi-envs "default,cuml,legacy-transformers,model-download"
  --job-name "${JOB_NAME}"
  --log-dir "${LOG_DIR}"
  --time "02:00:00"
  "${jet_submit_args[@]}"
)
if [[ -n "${SLURM_GRES:-}" ]]; then
  submit_cmd+=(--gres "${SLURM_GRES}")
fi
submit_cmd+=(-- pixi run --as-is bash /config/project/examples/slurm/ci_run_end_to_end.sh)
"${submit_cmd[@]}" | tee slurm_submit.log

JOB_ID=$(awk '/Job submitted with ID:/{print $NF}' slurm_submit.log | tail -n 1)
if [[ -z "${JOB_ID}" ]]; then
  echo "Could not determine SLURM job ID from submission output" >&2
  cat slurm_submit.log
  exit 1
fi

echo "Submitted SLURM end-to-end job ${JOB_ID}"

LOG_FILE="${LOG_DIR}/${JOB_NAME}_${JOB_ID}.log"
echo "SLURM job log will stream from ${LOG_FILE} once it is created"

if ! monitor_slurm_job "${JOB_ID}" "${LOG_FILE}" "${monitor_attempts}" 60; then
  exit 1
fi

export AWS_SHARED_CREDENTIALS_FILE="${AWS_CREDS_PATH}"

# Validate outputs using common functions
wait_for_s3_file "${SLURM_E2E_OUTPUT_CLIP_PATH}/summary.json" || exit 1
wait_for_s3_file "${SLURM_E2E_OUTPUT_DEDUP_PATH}/extraction/dedup_summary_0.01.csv" || exit 1
wait_for_s3_file "${SLURM_E2E_OUTPUT_DATASET_PATH}/v0/wdinfo_list.csv" || exit 1
if [[ "${SLURM_E2E_RUN_LANCE}" == "1" ]]; then
  wait_for_s3_file "${SLURM_E2E_OUTPUT_CLIP_LANCE_PATH}/summary.json" || exit 1
  wait_for_s3_file "${SLURM_E2E_OUTPUT_DATASET_LANCE_PATH}/v0/wdinfo_list.csv" || exit 1
fi

if ! summary_content=$(validate_s3_json "${SLURM_E2E_OUTPUT_CLIP_PATH}/summary.json"); then
  echo "${summary_content}" >&2
  exit 1
fi
echo "Split summary JSON is valid"

if [[ "${SLURM_E2E_RUN_LANCE}" == "1" ]]; then
  if ! lance_summary_content=$(validate_s3_json "${SLURM_E2E_OUTPUT_CLIP_LANCE_PATH}/summary.json"); then
    echo "${lance_summary_content}" >&2
    exit 1
  fi
  echo "Lance split summary JSON is valid"
fi
