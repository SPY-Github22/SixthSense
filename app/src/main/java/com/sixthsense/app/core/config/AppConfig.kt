package com.sixthsense.app.core.config

/**
 * Centralized safety, timing, sensor, and filesystem model invariants for SixthSense.
 * Zero cloud endpoints; all models are loaded strictly from the device filesystem.
 */
object AppConfig {
    // Spatial Safety Envelope
    const val MAX_ENVELOPE_METERS: Float = 2.5f
    const val DROP_OFF_DELTA_METERS: Float = 0.35f
    const val CAMERA_MOUNT_HEIGHT_METERS: Float = 1.25f

    // CameraX & Layer 1 Throttling
    const val CAMERA_WIDTH: Int = 640
    const val CAMERA_HEIGHT: Int = 480
    const val TARGET_FPS: Int = 18
    const val MIN_TARGET_FPS: Int = 15
    const val MAX_TARGET_FPS: Int = 20
    const val STATIONARY_FPS: Int = 2
    const val FRAME_GATE_GRID_WIDTH: Int = 32
    const val FRAME_GATE_GRID_HEIGHT: Int = 24
    const val FRAME_GATE_DELTA_THRESHOLD: Float = 4.5f
    const val FRAME_GATE_HEARTBEAT_MS: Long = 500L
    const val MEDIAN_FILTER_WINDOW: Int = 3

    // 50 Hz IMU Fusion & Stationary Gate
    const val IMU_SAMPLING_PERIOD_US: Int = 20_000
    const val IMU_FILTER_ALPHA: Float = 0.96f
    const val IMU_VARIANCE_WINDOW_SAMPLES: Int = 50
    const val STATIONARY_VARIANCE_THRESHOLD: Float = 0.08f
    const val STATIONARY_EXIT_HYSTERESIS_THRESHOLD: Float = 0.15f
    const val STATIONARY_CONFIRM_DURATION_NS: Long = 1_000_000_000L

    // Haptics
    const val HAPTIC_COOLDOWN_MS: Long = 250L
    const val HAPTIC_MIN_SCALE: Float = 0.35f
    const val HAPTIC_MAX_SCALE: Float = 1.0f

    // Proximity & Private Audio
    const val PROXIMITY_NEAR_THRESHOLD_CM: Float = 2.5f
    const val ASR_SAMPLE_RATE_HZ: Int = 16_000

    // Layer 1 & Layer 2 Device Filesystem Model Paths (NEVER bundled in APK assets/)
    const val MODELS_DIR_NAME: String = "models"
    const val DEPTH_MODEL_FILENAME: String = "depth_int8.tflite"
    const val OBSTACLE_MODEL_FILENAME: String = "obstacle_int8.tflite"
    const val VLM_MODEL_FILENAME: String = "gemma-4-E2B-it.litertlm"
    const val VLM_INACTIVITY_TIMEOUT_MS: Long = 60_000L
    const val DEFAULT_SCENE_QUERY_PROMPT: String =
        "Describe signs, bus numbers, or obstacles ahead concisely in 1-2 short sentences."

    // Foreground Service
    const val FGS_NOTIFICATION_ID: Int = 1001
    const val FGS_CHANNEL_ID: String = "sixthsense_nav_channel"
    const val ACTION_STOP_SERVICE: String = "com.sixthsense.app.ACTION_STOP_SERVICE"
}
