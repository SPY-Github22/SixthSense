# SixthSense

**100% offline, haptic-first spatial navigation co-pilot for Android**, engineered for blind and low-vision pedestrians navigating unstructured, high-noise environments (Indian streets, crowded markets, transit hubs).

---

## Problem Statement

- **White-cane blind spots:** Traditional white canes cannot detect head-height hazards (low awnings, overhanging branches, signboards) or sudden ground drop-offs (open drains, potholes, unmarked steps) ahead of the stride.
- **Cloud & audio-first failure modes:** Cloud vision apps incur 300 ms+ latency and fail in connectivity dead zones. Ambient street noise (75–85 dB) masks spoken TTS alerts, while earbuds block environmental sounds critical for pedestrian safety (approaching vehicles, horns).
- **SixthSense approach:** Deliver continuous spatial safety strictly through **noise-proof palm haptics** (Layer 1) and keep a **multimodal on-device VLM + offline ASR** completely unloaded until explicitly triggered (Layer 2), routing answers privately through the earpiece via the proximity sensor or open-ear Bluetooth.

---

## Architecture

```text
                       ┌─────────────────────────────────────────────┐
                       │         CameraX (640x480 YUV_420_888)       │
                       │         KEEP_ONLY_LATEST · 15-20 FPS        │
                       └──────────────┬──────────────┬───────────────┘
                                      │              │ (on-demand JPEG snapshot)
       ┌──────────────────────────────▼──────────┐   │
       │  LAYER 1 — Continuous Spatial Safety    │   │   ┌────────────────────────────────┐
       │  (NavigationForegroundService, FGS)     │   │   │  LAYER 2 — Event-Gated Reasoning│
       │                                         │   │   │  (Unloaded during normal walk)  │
       │  FrameChangeGate (32x24 lum delta)      │   │   │                                │
       │        │                                │   │   │  Vol-Down Trigger               │
       │  YuvToRgbTensorConverter (zero-Bitmap)  │   │   │   ├─ EnergyVad (16 kHz RMS)    │
       │        ├──► DepthEstimator (256x256)    │   │   │   └─ SherpaOnnxAsrEngine       │
       │        │     └─ DepthCalibrator         │   └──►│        │ (fallback: default)   │
       │        └──► ObstacleDetector (320x320)  │       │  LiteRtLmManager               │
       │                  │                      │       │   ├─ Dedicated LiteRtLmThread  │
       │  ImuFusionEngine (50 Hz)                │       │   ├─ Gemma 4 E2B (.litertlm)   │
       │   ├─ pitch/roll complementary filter    │       │   └─ 60s idle auto-unload      │
       │   └─ stationary gate (2 FPS throttle)   │       │        │                       │
       │                  │                      │       │  SentenceChunker (low TTFA)    │
       │  SpatialZoneAggregator (5 zones, 3-med) │       │        │                       │
       │   └─ HazardFusionEngine (inner 50% box) │       │  OfflineTtsEngine              │
       │                  │                      │       │   └─ ProximityAudioRouter      │
       │  HapticController (prio + 250ms cd)     │       │      (EARPIECE / BT / HELD)    │
       │   └─ API 31+ Primitives / Waveforms     │       └────────────────────────────────┘
       └─────────────────────────────────────────┘
```

### Spatial Zones & Priority Order
1. `DROP_OFF` (priority 3) — pitch-compensated ground chasm in `LOWER_GROUND` (preempts cooldowns & stationary suppression)
2. `HEAD_HEIGHT` (priority 2) — overhead hazard in `UPPER_HEAD` (preempts cooldowns & stationary suppression)
3. `CENTER OBSTACLE` (priority 1) — 2 low-tick bursts, scaled inversely with distance (`<= 2.5 m`)
4. `LEFT` / `RIGHT OBSTACLE` (priority 0) — 1 / 3 low-tick bursts (suppressed when stationary)

---

## Tech Stack & Toolchain

| Layer | Library / Version |
|---|---|
| Language / UI | Kotlin `2.4.0` (`compilerOptions` DSL), Jetpack Compose, Material 3 (high-contrast black/amber + TalkBack) |
| Android SDK | `compileSdk = 35`, `targetSdk = 35`, `minSdk = 26`, `abiFilters = ["arm64-v8a"]` |
| Build Toolchain | Gradle `8.14.4`, AGP `8.13.2`, R8/D8 `9.6.3` (dexes Java 25 bytecode in `litertlm-android:0.20.1+`) |
| Camera | CameraX `1.5.3` (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`) |
| Layer 1 Inference | LiteRT `2.5.0` (`CompiledModel` API, GPU → CPU fallback) + `litert-gpu:2.5.0` |
| Layer 2 VLM | LiteRT-LM `0.20.1` (`litertlm-android:0.20.1`, single-thread executor ownership) |
| Offline ASR | `sherpa-onnx` `arm64-v8a` AAR (optional drop-in via `app/libs/*.aar`) + `EnergyVad` |
| Offline TTS | Android `TextToSpeech` (offline voice preference: `en-IN`, `hi-IN`, `ml-IN`) + `SentenceChunker` |
| Testing | JUnit 4, Kotlin Coroutines Test `1.11.0`, MockK `1.13.13`, Robolectric `4.14.1`, Compose UI Test |

---

## Quickstart

### 1. Build & Run JVM/Robolectric Suite
```bash
./gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```
Output APK: `app/build/outputs/apk/debug/app-debug.apk` (`arm64-v8a`, zero bundled `.litertlm` weights).

### 2. Provision Optional Offline Weights & ASR AAR (Never Committed to Git)
```bash
# Downloads EfficientDet-Lite0 INT8 obstacle model and prints Gemma 4 E2B / Depth URLs
./scripts/fetch_models.sh

# Downloads sherpa-onnx arm64-v8a AAR into app/libs/ (gitignored)
./scripts/fetch_sherpa_aar.sh
```

### 3. Deploy & Profile on a Physical `arm64-v8a` Device
```bash
adb devices
./scripts/verify_device.sh
```
The script installs `app-debug.apk`, pushes any present weights in `./models/` (`depth_int8.tflite`, `obstacle_int8.tflite`, `gemma-4-E2B-it.litertlm`, `asr/*`) into `files/models/` via `adb shell run-as`, runs `:app:connectedDebugAndroidTest`, and saves battery/thermal/meminfo snapshots to `benchmarks/device_report.txt`.

### 4. Developer Debug Overlay (On-Device Self-Test)
Toggle **DEBUG OVERLAY: ON** to access the 5-zone depth heatmap, runtime status strip (`Depth: REAL|FAKE`, `Obstacle: REAL|FAKE`, `VLM`, `ASR`, `Audio`, `Haptics: API31 Primitives|Waveform Fallback`), 5 **Haptic Signature Tester** buttons, and **1-Tap Ground Calibration**.

---

## Benchmark Template (Fill from `benchmarks/device_report.txt`)

| Metric | Target | Measured (Device / SoC) |
|---|---|---|
| Layer 1 Inference + Fusion Latency (ms) | `< 40–60 ms` | `_TBD_` |
| Layer 1 Active Walking FPS | `15–20 FPS` | `_TBD_` |
| Stationary CPU / FPS Throttle | `2 FPS` | `_TBD_` |
| Layer 2 VLM Time-to-First-Token (TTFT) | `< 1.5 s` | `_TBD_` |
| 20-min Airplane Mode Battery Drain | `< 10%` | `_TBD_` |
| 20-min Peak Thermal Status | `LIGHT / NONE` | `_TBD_` |
| Peak PSS RAM (Layer 1 idle / Layer 2 loaded) | `< 250 MB / < 3.5 GB` | `_TBD_` |

---

## Project Layout

```text
app/src/main/java/com/sixthsense/app/
├── core/{config,model}/      # AppConfig safety invariants & immutable spatial models
├── sensors/                  # ImuFilterCore, ImuFusionEngine (50 Hz), ProximityAudioRouter
├── haptics/                  # HapticVocabulary (API 31+ / fallback), HapticController
├── perception/               # FrameChangeGate, YuvToRgbTensorConverter, DepthCalibrator,
│                             # DepthEstimator, ObstacleDetector, HazardFusionEngine,
│                             # SpatialZoneAggregator, CameraPipelineManager
├── reasoning/                # LiteRtLmManager, EnergyVad, OfflineAsrEngine,
│                             # SherpaOnnxAsrEngine, SceneQueryUseCase
├── audio/                    # SentenceChunker, OfflineTtsEngine
├── service/                  # NavigationForegroundService (camera|microphone)
└── ui/                       # NavigationViewModel, NavigationScreen (high-contrast + HUD)
scripts/                      # fetch_models.sh, fetch_sherpa_aar.sh, verify_device.sh
```
