#!/usr/bin/env bash
set -euo pipefail

# Idempotent model provisioning script for SixthSense (Layer 1 + Layer 2).
# NEVER commits model weights to Git; ./models/ is gitignored.

MODELS_DIR="${MODELS_DIR:-./models}"
FETCH_VLM="${FETCH_VLM:-0}"
mkdir -p "${MODELS_DIR}/asr"

DEPTH_URL="${DEPTH_URL:-https://huggingface.co/litert-community/depth-anything-v2-small/resolve/main/tflite/depth_anything_v2_small_wi8_afp32.tflite}"
OBSTACLE_URL="${OBSTACLE_URL:-https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite}"
VLM_URL="${VLM_URL:-https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm}"

download_if_missing() {
  local name="$1"
  local dest="$2"
  local url="$3"
  if [[ -f "${dest}" && "${FORCE:-0}" != "1" ]]; then
    echo "OK: ${name} already present at ${dest} ($(du -h "${dest}" | cut -f1))"
    return 0
  fi
  echo "Downloading ${name} -> ${dest}..."
  if ! curl -fL --retry 3 --connect-timeout 15 -o "${dest}.tmp" "${url}"; then
    rm -f "${dest}.tmp"
    echo "WARN: Could not fetch ${name} from ${url}"
    return 1
  fi
  mv "${dest}.tmp" "${dest}"
  echo "Downloaded ${name} ($(du -h "${dest}" | cut -f1))"
}

echo "=== SixthSense Model Provisioning ==="
echo "1. Layer 1 INT8 Obstacle Detector (EfficientDet-Lite0, 4.4 MB):"
download_if_missing "obstacle_int8.tflite" "${MODELS_DIR}/obstacle_int8.tflite" "${OBSTACLE_URL}"

echo ""
echo "2. Layer 1 Monocular Depth (Depth Anything V2 Small wi8_afp32, 26.4 MB):"
download_if_missing "depth_int8.tflite" "${MODELS_DIR}/depth_int8.tflite" "${DEPTH_URL}"

echo ""
echo "3. Layer 2 VLM (Gemma 4 E2B IT .litertlm, 2.31 GB, ungated):"
if [[ -f "${MODELS_DIR}/gemma-4-E2B-it.litertlm" ]]; then
  echo "OK: gemma-4-E2B-it.litertlm already present ($(du -h "${MODELS_DIR}/gemma-4-E2B-it.litertlm" | cut -f1))"
elif [[ "${FETCH_VLM}" == "1" ]]; then
  download_if_missing "gemma-4-E2B-it.litertlm" "${MODELS_DIR}/gemma-4-E2B-it.litertlm" "${VLM_URL}"
else
  echo "SKIP (pass FETCH_VLM=1 to download the 2.31 GB file automatically):"
  echo "  FETCH_VLM=1 ./scripts/fetch_models.sh"
fi

echo ""
echo "4. Summary of ${MODELS_DIR}:"
ls -lh "${MODELS_DIR}" || true
