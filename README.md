# SixthSense

Offline, haptic-first spatial navigation co-pilot for blind and low-vision pedestrians navigating unstructured, high-noise environments.

## Architecture

- **Layer 1 (Continuous Spatial Safety Loop):** Quantized INT8 monocular depth + obstacle detection via LiteRT `CompiledModel` (CameraX 640x480, 15-20 FPS, target <40-60 ms) fused with 50 Hz IMU complementary filtering and stationary gating, outputting noise-proof palm haptics across 5 spatial zones (`LEFT`, `CENTER`, `RIGHT`, `UPPER_HEAD`, `LOWER_GROUND`).
- **Layer 2 (Event-Gated On-Demand VLM + ASR):** Remains unloaded during normal walking. Triggered via volume button press, combines camera frame + offline ASR (`sherpa-onnx` abstraction) into on-device `Gemma 4 E2B` (`LiteRT-LM`) and streams private spoken responses routed via proximity sensor / open-ear Bluetooth.

## Build & Verify

```bash
./gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

## Model Provisioning

Do NOT bundle `.litertlm` weights inside `assets/` or the APK. Push models to device filesystem via:
`./scripts/verify_device.sh` (places weights in `files/models/` via `adb shell run-as`).

## Branch Metadata

- `main`: Phased TDD implementation (Phase 0 -> Phase 7).
