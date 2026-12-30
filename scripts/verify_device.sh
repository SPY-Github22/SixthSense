#!/usr/bin/env bash
set -euo pipefail

PKG="com.sixthsense.app"
MODELS_DIR="${MODELS_DIR:-./models}"
BENCH_DIR="${BENCH_DIR:-./benchmarks}"
REPORT_FILE="${BENCH_DIR}/device_report.txt"
APK_PATH="app/build/outputs/apk/debug/app-debug.apk"

echo "=== SixthSense Physical Device Verification ==="
echo "1. Checking attached adb devices..."
DEVICE_COUNT="$(adb devices | awk 'NR>1 && $2=="device"{count++} END{print count+0}')"
if [[ "${DEVICE_COUNT}" -eq 0 ]]; then
  echo "ERROR: No physical Android device attached via adb devices."
  echo "Connect an arm64-v8a device with USB debugging enabled and re-run."
  exit 1
fi
adb devices -l

echo "2. Installing debug APK..."
if [[ ! -f "${APK_PATH}" ]]; then
  ./gradlew :app:assembleDebug
fi
adb install -r "${APK_PATH}"

echo "3. Pushing available models from ${MODELS_DIR} to app files/models/..."
adb shell run-as "${PKG}" mkdir -p files/models files/models/asr
for model_file in depth_int8.tflite obstacle_int8.tflite gemma-4-E2B-it.litertlm; do
  if [[ -f "${MODELS_DIR}/${model_file}" ]]; then
    echo "   Pushing ${model_file}..."
    adb push "${MODELS_DIR}/${model_file}" "/data/local/tmp/${model_file}"
    adb shell run-as "${PKG}" cp "/data/local/tmp/${model_file}" "files/models/${model_file}"
    adb shell rm -f "/data/local/tmp/${model_file}"
  else
    echo "   SKIP: ${MODELS_DIR}/${model_file} not found (safe fallback/MODEL_MISSING active)."
  fi
done

if [[ -d "${MODELS_DIR}/asr" ]]; then
  for asr_file in "${MODELS_DIR}"/asr/*; do
    [[ -f "${asr_file}" ]] || continue
    base="$(basename "${asr_file}")"
    echo "   Pushing asr/${base}..."
    adb push "${asr_file}" "/data/local/tmp/${base}"
    adb shell run-as "${PKG}" cp "/data/local/tmp/${base}" "files/models/asr/${base}"
    adb shell rm -f "/data/local/tmp/${base}"
  done
fi
adb shell run-as "${PKG}" ls -lh files/models files/models/asr

echo "4. Running instrumented tests..."
./gradlew :app:connectedDebugAndroidTest

echo "5. Capturing profiling snapshot -> ${REPORT_FILE}"
mkdir -p "${BENCH_DIR}"
{
  echo "=== SixthSense Device Profiling Report ==="
  echo "Timestamp: $(date -Iseconds)"
  echo "Device: $(adb shell getprop ro.product.model | tr -d '\r') (Android $(adb shell getprop ro.build.version.release | tr -d '\r'), API $(adb shell getprop ro.build.version.sdk | tr -d '\r'))"
  echo ""
  echo "--- BATTERY ---"
  adb shell dumpsys battery
  echo ""
  echo "--- THERMAL ---"
  adb shell dumpsys thermalservice
  echo ""
  echo "--- MEMINFO (${PKG}) ---"
  adb shell dumpsys meminfo "${PKG}"
} > "${REPORT_FILE}"

echo "Saved profiling report to ${REPORT_FILE}."
echo "Done."
