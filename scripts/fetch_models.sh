#!/usr/bin/env bash
set -euo pipefail

# Idempotent model provisioning script for SixthSense (Layer 1 + Layer 2).
# NEVER commits model weights to Git; ./models/ is gitignored.

MODELS_DIR="${MODELS_DIR:-./models}"
FETCH_VLM="${FETCH_VLM:-0}"
mkdir -p "${MODELS_DIR}/asr"

DEPTH_URL="${DEPTH_URL:-https://huggingface.co/foodforever/midas_v21_small.tflite/resolve/main/midas_v21_small.tflite}"
OBSTACLE_URL="${OBSTACLE_URL:-https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip}"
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
echo "1. Layer 1 INT8 Obstacle Detector (SSD-MobileNet v1 COCO, built-in NMS, 4.0 MB):"
if [[ -f "${MODELS_DIR}/obstacle_int8.tflite" && "${FORCE:-0}" != "1" ]]; then
  echo "OK: obstacle_int8.tflite already present at ${MODELS_DIR}/obstacle_int8.tflite ($(du -h "${MODELS_DIR}/obstacle_int8.tflite" | cut -f1))"
else
  ZIP_TMP="${MODELS_DIR}/ssd_mobilenet.zip.tmp"
  echo "Downloading SSD-MobileNet v1 INT8 zip -> ${ZIP_TMP}..."
  if curl -fL --retry 3 --connect-timeout 15 -o "${ZIP_TMP}" "${OBSTACLE_URL}"; then
    unzip -p "${ZIP_TMP}" detect.tflite > "${MODELS_DIR}/obstacle_int8.tflite.tmp"
    mv "${MODELS_DIR}/obstacle_int8.tflite.tmp" "${MODELS_DIR}/obstacle_int8.tflite"
    rm -f "${ZIP_TMP}"
    echo "Extracted obstacle_int8.tflite ($(du -h "${MODELS_DIR}/obstacle_int8.tflite" | cut -f1))"
  else
    rm -f "${ZIP_TMP}"
    echo "WARN: Could not fetch obstacle detector from ${OBSTACLE_URL}"
  fi
fi

echo ""
echo "2. Layer 1 Monocular Depth (MiDaS v2.1 Small 256x256 NHWC, 63.3 MB):"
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
