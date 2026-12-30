#!/usr/bin/env bash
set -euo pipefail

# SixthSense end-to-end realistic 3D road simulation orchestrator.
# Supports BOTH headless Blender 3D Indian street AND real recorded phone videos (--video).
#
# Examples:
#   ./scripts/run_road_sim.sh                         # Full 300-frame Blender + Real Models + Kotlin + MP4
#   ./scripts/run_road_sim.sh --skip-render           # Re-run Stage 2-4 on existing sim/output
#   ./scripts/run_road_sim.sh --video street.mp4      # Replay real recorded phone clip through Stage 2-4

OUT_DIR="${OUT_DIR:-sim/output}"
FRAMES=300
MODE="both"
SKIP_RENDER=0
VIDEO_PATH=""
VIDEO_FPS=10
MAX_FRAMES=0
ALLOW_CPU=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --skip-render) SKIP_RENDER=1; shift ;;
    --video) VIDEO_PATH="$2"; shift 2 ;;
    --fps) VIDEO_FPS="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --allow-cpu) ALLOW_CPU=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ABS_OUT="$(realpath -m "${OUT_DIR}")"
mkdir -p "${ABS_OUT}"

# Stage 1: Blender 3D Street (skipped when using --video or --skip-render)
if [[ -z "${VIDEO_PATH}" && "${SKIP_RENDER}" == "0" ]]; then
  echo "=== Stage 1: Headless Blender 5.3.1 3D Street (NVIDIA GPU) ==="
  BLENDER_ARGS=(--out-dir "${ABS_OUT}" --frames "${FRAMES}")
  [[ "${ALLOW_CPU}" == "1" ]] && BLENDER_ARGS+=(--allow-cpu)
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    blender --background --python sim/blender_road_scene.py -- "${BLENDER_ARGS[@]}"
fi

# Ensure isolated Python venv with ai-edge-litert 2.5.0
if [[ ! -x sim/.venv/bin/python ]]; then
  echo "=== Setting up sim/.venv (ai-edge-litert 2.5.0) ==="
  uv venv --python 3.12 sim/.venv
  uv pip install --python sim/.venv/bin/python ai-edge-litert numpy pillow matplotlib
fi

# Stage 2: Real TFLite Inference (MiDaS v2.1 Small + SSD-MobileNet v1 INT8)
echo "=== Stage 2: Real On-Device TFLite Inference ==="
INF_ARGS=(--out-dir "${ABS_OUT}" --models-dir models --video-fps "${VIDEO_FPS}")
[[ -n "${VIDEO_PATH}" ]] && INF_ARGS+=(--video "${VIDEO_PATH}")
[[ "${MAX_FRAMES}" -gt 0 ]] && INF_ARGS+=(--max-frames "${MAX_FRAMES}")
sim/.venv/bin/python sim/run_models_on_sim.py "${INF_ARGS[@]}"

# Stage 3: Actual Kotlin Pipeline Replay (strict synthetic timestamps)
echo "=== Stage 3: Kotlin SixthSense Replay (Oracle + Real) ==="
REPLAY_MODE="${MODE}"
[[ -n "${VIDEO_PATH}" ]] && REPLAY_MODE="real"
./gradlew :app:testDebugUnitTest --tests "*RealRoadReplayTest" \
  "-Dsixthsense.sim.dir=${ABS_OUT}" \
  "-Dsixthsense.sim.mode=${REPLAY_MODE}" \
  --max-workers=4

# Stage 4: Diagnostic MP4 Dashboard + Quantitative report.md
echo "=== Stage 4: Rendering 1280x720 Dashboard MP4 + report.md ==="
sim/.venv/bin/python sim/render_sim_video.py --out-dir "${ABS_OUT}" --fps "${VIDEO_FPS}"

echo "=== COMPLETE ==="
ls -lh "${ABS_OUT}/sixthsense_road_sim.mp4" "${ABS_OUT}/report.md"
