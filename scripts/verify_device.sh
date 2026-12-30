#!/usr/bin/env bash
set -euo pipefail

PKG="com.sixthsense.app"
MODELS_DIR="${MODELS_DIR:-./models}"
LOG_DIR="${LOG_DIR:-./profiling_logs}"
APK_PATH="app/build/outputs/apk/debug/app-debug.apk"

echo "=== SixthSense Physical Device Verification ==="
echo "1. Checking attached adb devices..."
DEVICE_COUNT="$(adb devices | awk 'NR>1 && $2=="device"{count++} END{print count+0}')"
if [[ "${DEVICE_COUNT}" -eq 0 ]]; then
  echo "ERROR: No physical Android device attached via adb devices."
  echo "Connect a device with USB debugging enabled and re-run."
  exit 1
fi
adb devices -l

echo "2. Installing debug APK..."
if [[ ! -f "${APK_PATH}" ]]; then
  ./gradlew :app:assembleDebug
fi
adb install -r "${APK_PATH}"

echo "3. Pushing local models (if present in ${MODELS_DIR}) to app files/models/..."
adb shell run-as "${PKG}" mkdir -p files/models
for model_file in depth_int8.tflite obstacle_int8.tflite gemma-4-E2B-it.litertlm; do
  if [[ -f "${MODELS_DIR}/${model_file}" ]]; then
    echo "   Pushing ${model_file}..."
    adb push "${MODELS_DIR}/${model_file}" "/data/local/tmp/${model_file}"
    adb shell run-as "${PKG}" cp "/data/local/tmp/${model_file}" "files/models/${model_file}"
    adb shell rm -f "/data/local/tmp/${model_file}"
  else
    echo "   SKIP: ${MODELS_DIR}/${model_file} not found (app will stay in safe fallback/MODEL_MISSING mode)."
  fi
done
adb shell run-as "${PKG}" ls -lh files/models

echo "4. Running instrumented tests..."
./gradlew :app:connectedDebugAndroidTest

echo "5. Capturing baseline profiling logs (Airplane Mode recommended)..."
mkdir -p "${LOG_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
adb shell dumpsys battery > "${LOG_DIR}/battery_baseline_${TS}.txt"
adb shell dumpsys thermalservice > "${LOG_DIR}/thermal_baseline_${TS}.txt"
adb shell dumpsys meminfo "${PKG}" > "${LOG_DIR}/meminfo_baseline_${TS}.txt"

echo "To capture a 20-minute post-walk Airplane Mode profile, run:"
echo "  sleep 1200 && adb shell dumpsys battery > ${LOG_DIR}/battery_20m_${TS}.txt && adb shell dumpsys thermalservice > ${LOG_DIR}/thermal_20m_${TS}.txt && adb shell dumpsys meminfo ${PKG} > ${LOG_DIR}/meminfo_20m_${TS}.txt"
echo "Done."
