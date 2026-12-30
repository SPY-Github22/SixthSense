#!/usr/bin/env bash
set -euo pipefail

# Idempotent model provisioning script for SixthSense (Layer 1 + Layer 2).
# NEVER commits model weights to Git; ./models/ is gitignored.

MODELS_DIR="${MODELS_DIR:-./models}"
mkdir -p "${MODELS_DIR}/asr"

OBSTACLE_URL="${OBSTACLE_URL:-https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite}"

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
    echo "WARN: Could not fetch ${name} from ${url} (check network or override URL env var)."
    return 1
  fi
  mv "${dest}.tmp" "${dest}"
  echo "Downloaded ${name} ($(du -h "${dest}" | cut -f1))"
}

echo "=== SixthSense Model Provisioning ==="
echo "1. Layer 1 INT8 Obstacle Detector (EfficientDet-Lite0):"
download_if_missing "obstacle_int8.tflite" "${MODELS_DIR}/obstacle_int8.tflite" "${OBSTACLE_URL}" || true

echo ""
echo "2. Layer 1 Monocular Depth (MiDaS Small / Depth Anything V2 Small INT8):"
if [[ -f "${MODELS_DIR}/depth_int8.tflite" ]]; then
  echo "OK: depth_int8.tflite already present ($(du -h "${MODELS_DIR}/depth_int8.tflite" | cut -f1))"
else
  echo "NOTE: Set DEPTH_URL to your quantized MiDaS Small (256x256) or Depth Anything V2 Small .tflite export."
  echo "      Example (Hugging Face / LiteRT export):"
  echo "        curl -fL -o ${MODELS_DIR}/depth_int8.tflite <YOUR_MIDAS_OR_DEPTH_ANYTHING_TFLITE_URL>"
fi

echo ""
echo "3. Layer 2 VLM (Gemma 4 E2B IT .litertlm, ~2.6 GB):"
if [[ -f "${MODELS_DIR}/gemma-4-E2B-it.litertlm" ]]; then
  echo "OK: gemma-4-E2B-it.litertlm already present ($(du -h "${MODELS_DIR}/gemma-4-E2B-it.litertlm" | cut -f1))"
else
  echo "Manual fetch required (accept license on Hugging Face first):"
  echo "  huggingface-cli download litert-community/gemma-4-E2B-it-litertlm gemma-4-E2B-it.litertlm --local-dir ${MODELS_DIR}"
  echo "  # Or via curl with HF_TOKEN:"
  echo "  curl -fL -H \"Authorization: Bearer \$HF_TOKEN\" -o ${MODELS_DIR}/gemma-4-E2B-it.litertlm \\"
  echo "    \"https://huggingface.co/litert-community/gemma-4-E2B-it-litertlm/resolve/main/gemma-4-E2B-it.litertlm\""
fi

echo ""
echo "4. Summary of ${MODELS_DIR}:"
ls -lh "${MODELS_DIR}" || true
