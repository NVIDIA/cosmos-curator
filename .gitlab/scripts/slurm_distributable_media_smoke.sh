#!/usr/bin/env bash
# Run redistributable media smoke tests on the SLURM cluster.

set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"

DISTRIBUTABLE_SMOKE_MODE="${DISTRIBUTABLE_SMOKE_MODE:-bare}"

case "${DISTRIBUTABLE_SMOKE_MODE}" in
  bare|mounted-ffmpeg)
    ;;
  *)
    echo "Unsupported DISTRIBUTABLE_SMOKE_MODE=${DISTRIBUTABLE_SMOKE_MODE}" >&2
    exit 1
    ;;
esac

: "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT in the cluster profile}"
: "${SLURM_CPU_PARTITION:?Set SLURM_CPU_PARTITION in the cluster profile}"
: "${WORKSPACE_DIR:?Set WORKSPACE_DIR in the cluster profile}"
: "${CURATOR_PACKAGE_CACHE_DIR:?Set CURATOR_PACKAGE_CACHE_DIR in the cluster profile}"

IMAGE_TAG="$(get_image_tag)"
FULL_IMAGE="${NVCF_DEV_DISTRIBUTABLE_IMAGE}:${IMAGE_TAG}"
BUILD_IMAGE_NAME_SBATCH="${FULL_IMAGE/:5005\///}"

LOG_DIR="${CI_PROJECT_DIR}/slurm_distributable_smoke_logs"
REMOTE_FILES_DIR="${CI_PROJECT_DIR}/slurm_distributable_smoke_remote_files"
mkdir -p "${LOG_DIR}" "${REMOTE_FILES_DIR}"

export SLURM_LOG_DIR="${LOG_DIR}"

MOUNTS=(
  "${CI_PROJECT_DIR}:/config/project:ro"
)
if [[ "${DISTRIBUTABLE_SMOKE_MODE}" == "mounted-ffmpeg" ]]; then
  if [[ -z "${DISTRIBUTABLE_FFMPEG_PREFIX:-}" ]]; then
    : "${DISTRIBUTABLE_FFMPEG_BASE_PATH:?Set DISTRIBUTABLE_FFMPEG_BASE_PATH or DISTRIBUTABLE_FFMPEG_PREFIX}"
    ffmpeg_version="$(sed -n 's/^ENV FFMPEG_VERSION=//p' "${CI_PROJECT_DIR}/package/cosmos_curator/default.dockerfile.jinja2")"
    : "${ffmpeg_version:?Could not read FFMPEG_VERSION from the redistributable Dockerfile template}"
    DISTRIBUTABLE_FFMPEG_PREFIX="${DISTRIBUTABLE_FFMPEG_BASE_PATH%/}/ffmpeg-${ffmpeg_version}/.pixi/envs/default"
  fi
  for executable in ffmpeg ffprobe; do
    executable_path="${DISTRIBUTABLE_FFMPEG_PREFIX}/bin/${executable}"
    if [[ ! -x "${executable_path}" ]]; then
      printf 'Mounted FFmpeg smoke cannot execute %s on %s (user %s)\n' \
        "${executable_path}" "$(hostname)" "$(id -un)" >&2
      exit 1
    fi
  done
  MOUNTS+=("${DISTRIBUTABLE_FFMPEG_PREFIX}:/opt/ffmpeg:ro")
fi
MOUNTS_STR=$(IFS=, ; echo "${MOUNTS[*]}")

CONTAINER_ENV=(
  "PYTHONUNBUFFERED=1"
  "NVIDIA_VISIBLE_DEVICES=void"
  "CONDA_OVERRIDE_CUDA=13.2.1"
)
CONTAINER_ENV_STR=$(IFS=, ; echo "${CONTAINER_ENV[*]}")

setup_jet_enroot_credentials "${FULL_IMAGE%%/*}"
unset NGC_REGISTRY_KEY VAULT_JWT_TOKEN

JOB_MODE="${DISTRIBUTABLE_SMOKE_MODE//-/_}"
JOB_NAME="${SLURM_ACCOUNT}-cosmos_curator_distributable_${JOB_MODE}.${CI_JOB_ID}"
slurm_run_minutes=60
slurm_queue_minutes=60
poll_interval_seconds=30

submit_cmd=(
  cosmos-curator slurm submit
  --login-node localhost
  --account "${SLURM_ACCOUNT}"
  --partition "${SLURM_CPU_PARTITION}"
  --workspace-path "${WORKSPACE_DIR}"
  --cache-path "${CURATOR_PACKAGE_CACHE_DIR}"
  --no-mount-s3-creds
  --remote-files-path "${REMOTE_FILES_DIR}"
  --container-image "${BUILD_IMAGE_NAME_SBATCH}"
  --container-mounts "${MOUNTS_STR}"
  --environment "${CONTAINER_ENV_STR}"
  --job-name "${JOB_NAME}"
  --log-dir "${LOG_DIR}"
  --time "${slurm_run_minutes}"
)
if [[ -n "${SLURM_CPU_QOS:-}" ]]; then
  submit_cmd+=(--qos "${SLURM_CPU_QOS}")
fi
submit_cmd+=(
  --
  pixi run --as-is -e default python /config/project/.gitlab/scripts/distributable_media_smoke.py
  --mode "${DISTRIBUTABLE_SMOKE_MODE}"
)
"${submit_cmd[@]}" | tee "slurm_distributable_smoke_${JOB_MODE}.submit.log"

JOB_ID=$(awk '/Job submitted with ID:/{print $NF}' "slurm_distributable_smoke_${JOB_MODE}.submit.log" | tail -n 1)
if [[ -z "${JOB_ID}" ]]; then
  echo "Could not determine SLURM job ID from submission output" >&2
  cat "slurm_distributable_smoke_${JOB_MODE}.submit.log"
  exit 1
fi

echo "Submitted redistributable media smoke job ${JOB_ID} (${DISTRIBUTABLE_SMOKE_MODE})"

LOG_FILE="${LOG_DIR}/${JOB_NAME}_${JOB_ID}.log"
echo "SLURM job log will stream from ${LOG_FILE} once it is created"

# Allow for Slurm queueing, the allocation walltime, and polling overhead.
monitor_attempts=$(((slurm_queue_minutes + slurm_run_minutes + 5) * 60 / poll_interval_seconds))
if ! monitor_slurm_job "${JOB_ID}" "${LOG_FILE}" "${monitor_attempts}" "${poll_interval_seconds}"; then
  exit 1
fi
