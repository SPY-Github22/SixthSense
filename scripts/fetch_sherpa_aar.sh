#!/usr/bin/env bash
set -euo pipefail

# Downloads the official sherpa-onnx arm64-v8a Android AAR into app/libs/.
# Idempotent: skips download if an AAR already exists unless FORCE=1.

SHERPA_VERSION="${SHERPA_VERSION:-1.10.42}"
LIBS_DIR="app/libs"
OUT_AAR="${LIBS_DIR}/sherpa-onnx-${SHERPA_VERSION}.aar"
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/sherpa-onnx-${SHERPA_VERSION}.aar"

mkdir -p "${LIBS_DIR}"

if [[ -f "${OUT_AAR}" && "${FORCE:-0}" != "1" ]]; then
  echo "OK: ${OUT_AAR} already exists ($(du -h "${OUT_AAR}" | cut -f1))."
  exit 0
fi

echo "Downloading sherpa-onnx Android AAR v${SHERPA_VERSION}..."
if command -v curl >/dev/null 2>&1; then
  curl -fL --retry 3 --connect-timeout 15 -o "${OUT_AAR}.tmp" "${URL}" || {
    rm -f "${OUT_AAR}.tmp"
    echo "WARN: Could not download ${URL} (offline or version moved)."
    echo "Manual download: fetch sherpa-onnx-android arm64-v8a AAR from https://github.com/k2-fsa/sherpa-onnx/releases"
    echo "and place it in ${LIBS_DIR}/"
    exit 1
  }
  mv "${OUT_AAR}.tmp" "${OUT_AAR}"
else
  echo "ERROR: curl not found."
  exit 1
fi

echo "Downloaded ${OUT_AAR} ($(du -h "${OUT_AAR}" | cut -f1))."
echo "Note: app/libs/*.aar is gitignored and never committed."
