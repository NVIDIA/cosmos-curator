#!/usr/bin/env bash
set -euo pipefail

# Install pixi environments inside the container from the Lustre-mounted cache.
# This writes .pixi to local container storage so Python imports are fast.
# GPU_TEST_ENVS, when set, replaces the default list with additional envs that
# are not installed on every merge request.
if [[ -n "${GPU_TEST_ENVS:-}" ]]; then
  # shellcheck disable=SC2206
  ENVS=(${GPU_TEST_ENVS})
  if [[ ${#ENVS[@]} -eq 0 ]]; then
    echo "GPU_TEST_ENVS is set but names no environments" >&2
    exit 1
  fi
else
  ENVS=(default legacy-transformers)
fi
ENV_ARGS=()
for e in "${ENVS[@]}"; do ENV_ARGS+=(-e "$e"); done
echo "Installing pixi environments: ${ENVS[*]}"
(TIMEFORMAT='Pixi GPU test container environment install took %3R s'; time pixi install --frozen "${ENV_ARGS[@]}")

# If the build_xenna_wheels CI job uploaded a wheel artifact, override the
# pixi-installed cosmos-xenna in each env with the locally-built wheel. The
# CI job mounts ${CI_PROJECT_DIR} as /config/project inside the container, so
# the artifact lives at /config/project/cosmos-xenna/target/wheels/. The
# helper is a no-op when the artifact is absent.
WHEEL_DIR="/config/project/cosmos-xenna/target/wheels" \
    bash /config/project/.gitlab/scripts/install_local_xenna_into_pixi.sh "${ENVS[@]}"

# Run tests for each environment with unique report files and coverage.
# The `gpu-test` task bakes in `pytest -m env <test paths>`; the flags below are
# forwarded to pytest.
for env in "${ENVS[@]}"; do
  test_cmd=(gpu-test)
  # paddlepaddle-gpu is not in the lockfile. The full image runs this
  # post_install; the slim job has to run it before the tests.
  if [[ "$env" == "paddle-ocr" ]]; then
    echo "Running paddle-ocr post_install"
    pixi run --as-is -e paddle-ocr bash /config/project/package/cosmos_curator/envs/paddle-ocr/post_install.sh
    # The smoke file is not named test_*.py, so gpu-test's directory collection skips it.
    test_cmd=(pytest -m env tests/cosmos_curator/pipelines/video/filtering/aesthetics/manual_artificial_text_filter_smoke.py)
  fi
  echo "Running tests for $env environment"
  pixi run --as-is -e $env "${test_cmd[@]}" -n "${PYTEST_XDIST_WORKERS}" \
    --junitxml="/config/project/$env-report.xml" \
    --cov=cosmos_curator \
    --cov-report=term \
    --cov-report=xml:/config/project/$env-coverage.xml \
    --cov-report=html:/config/project/$env-htmlcov

  # Save the coverage data file for each environment
  if [ -f .coverage ]; then
    cp .coverage /config/project/.coverage.gpu_$env
  fi
done
