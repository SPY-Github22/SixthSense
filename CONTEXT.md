# SixthSense — Context & Phase Gate State

One job: track phase-gated verification status, inputs, and invariants for SixthSense.

## Inputs
- Project root: `/home/sudpy/Projects/SixthSense`
- SDK: `/home/sudpy/Android/Sdk` (set in gitignored `local.properties`)
- Rules: zero cloud APIs, no `.litertlm` in `assets/`, single-thread executor owns LiteRT-LM, always close `ImageProxy` in `finally`.

## Phase Gates
- Gate 0: pass (5/5 unit tests, assembleDebug exit 0, Kotlin 2.4.0 + R8 9.6.3 for litertlm-android:0.20.1)
- Gate 1: pass (4/4 ImuFilterCoreTest)
- Gate 2: pass (5/5 HapticVocabularyTest + HapticControllerTest)
- Gate 3: pass (7/7 FrameChangeGateTest + SpatialZoneAggregatorTest + CameraPipelineThrottleTest)
- Gate 4: pass (25/25 total unit tests, GPU->CPU fallback + <10ms benchmark)
- Gate 5: pass (4/4 LiteRtLmManagerTest)
- Gate 6: pass (4/4 SentenceChunkerTest + ProximityAudioRouterTest)
- Gate 7: pass (35/35 unit + Robolectric Compose tests, lintDebug 0 errors, assembleDebug BUILD SUCCESSFUL, verify_device.sh bash -n exit 0)
- Gate 8: pass (41/41 tests, .kotlin removed from Git, real tensor parity + calibration + fusion)
- Gate 9: pass (46/46 tests, EnergyVad + SherpaOnnxAsrEngine + fetch_sherpa_aar.sh)
- Gate 10: pass (46/46 tests, lintDebug 0 errors, assembleDebug exit 0, scripts bash -n exit 0)
- Gate 11: in_progress

## Check
```bash
./gradlew :app:testDebugUnitTest :app:assembleDebug
```
