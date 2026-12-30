# SixthSense

Offline, haptic-first spatial navigation co-pilot for Android (Kotlin + Jetpack Compose + LiteRT + LiteRT-LM).

## Where things live

| Path | What it holds |
|---|---|
| `app/src/main/java/com/sixthsense/app/core/` | Domain models and `AppConfig` invariants |
| `app/src/main/java/com/sixthsense/app/sensors/` | 50 Hz IMU fusion and proximity audio router |
| `app/src/main/java/com/sixthsense/app/haptics/` | Haptic vocabulary and priority controller |
| `app/src/main/java/com/sixthsense/app/perception/` | Frame gating, zone aggregation, CameraX, LiteRT runners |
| `app/src/main/java/com/sixthsense/app/reasoning/` | `LiteRtLmManager`, offline ASR, `SceneQueryUseCase` |
| `app/src/main/java/com/sixthsense/app/audio/` | Sentence-chunked offline TTS engine |
| `app/src/main/java/com/sixthsense/app/service/` | `NavigationForegroundService` (`camera|microphone`) |
| `app/src/main/java/com/sixthsense/app/ui/` | `NavigationViewModel` and accessible Compose UI |
| `app/src/test/` | JVM + Robolectric gate unit tests |
| `scripts/verify_device.sh` | Physical device provisioning and profiling script |

## Route by task

| If | Go to | Then stop at |
|---|---|---|
| checking build/gate status | [CONTEXT.md](CONTEXT.md) | recorded gate checks |
| running unit tests | `./gradlew :app:testDebugUnitTest` | 0 failures |
| building debug APK | `./gradlew :app:assembleDebug` | exit 0 |

## The one rule

Phase N+1 does not start until every test in Phase N's gate passes with 0 failures. Zero cloud dependencies; never bundle `.litertlm` weights in `assets/`.
