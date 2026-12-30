package com.sixthsense.app.sensors

import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.ImuState
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Pure-Kotlin complementary filter and rolling variance stationary detector.
 * Decoupled from Android SensorEvent so it can be deterministically unit-tested.
 */
class ImuFilterCore(
    private val alpha: Float = AppConfig.IMU_FILTER_ALPHA,
    private val varianceWindowSize: Int = AppConfig.IMU_VARIANCE_WINDOW_SAMPLES,
    private val stationaryEnterThreshold: Float = AppConfig.STATIONARY_VARIANCE_THRESHOLD,
    private val stationaryExitThreshold: Float = AppConfig.STATIONARY_EXIT_HYSTERESIS_THRESHOLD,
    private val stationaryConfirmDurationNs: Long = AppConfig.STATIONARY_CONFIRM_DURATION_NS
) {
    private var pitchDeg: Float = 0f
    private var rollDeg: Float = 0f
    private var accelVariance: Float = 0f
    private var isStationary: Boolean = false
    private var lastTimestampNs: Long? = null
    private var hasOrientationInit: Boolean = false

    private val magnitudeWindow = FloatArray(varianceWindowSize)
    private val timestampWindow = LongArray(varianceWindowSize)
    private var windowWriteIdx: Int = 0
    private var windowCount: Int = 0

    fun update(
        ax: Float,
        ay: Float,
        az: Float,
        gx: Float,
        gy: Float,
        gz: Float,
        timestampNs: Long
    ): ImuState {
        if (!ax.isFinite() || !ay.isFinite() || !az.isFinite() ||
            !gx.isFinite() || !gy.isFinite() || !gz.isFinite()
        ) {
            return currentState(lastTimestampNs ?: timestampNs)
        }

        val accelPitchDeg = Math.toDegrees(
            atan2(ay.toDouble(), sqrt((ax * ax + az * az).toDouble()))
        ).toFloat()
        val accelRollDeg = Math.toDegrees(
            atan2(-ax.toDouble(), az.toDouble())
        ).toFloat()

        val prevTs = lastTimestampNs
        if (!hasOrientationInit || prevTs == null) {
            pitchDeg = safeFinite(accelPitchDeg, 0f)
            rollDeg = safeFinite(accelRollDeg, 0f)
            hasOrientationInit = true
            lastTimestampNs = timestampNs
        } else {
            val dtSec = (timestampNs - prevTs) * 1e-9f
            lastTimestampNs = timestampNs

            if (dtSec > 0f && dtSec <= MAX_VALID_DT_SEC && dtSec.isFinite()) {
                val gyroXDegPerSec = (gx * RAD_TO_DEG).toFloat()
                val gyroYDegPerSec = (gy * RAD_TO_DEG).toFloat()

                val fusedPitch = alpha * (pitchDeg + gyroXDegPerSec * dtSec) + (1f - alpha) * accelPitchDeg
                val fusedRoll = alpha * (rollDeg + gyroYDegPerSec * dtSec) + (1f - alpha) * accelRollDeg

                pitchDeg = safeFinite(fusedPitch, accelPitchDeg)
                rollDeg = safeFinite(fusedRoll, accelRollDeg)
            }
            // If dt <= 0 or dt > 0.5s, skip integration step cleanly without NaN/Infinity.
        }

        val magnitude = sqrt(ax * ax + ay * ay + az * az)
        if (magnitude.isFinite()) {
            magnitudeWindow[windowWriteIdx] = magnitude
            timestampWindow[windowWriteIdx] = timestampNs
            windowWriteIdx = (windowWriteIdx + 1) % varianceWindowSize
            if (windowCount < varianceWindowSize) {
                windowCount++
            }
        }

        accelVariance = computeWindowVariance()
        updateStationaryState()

        return currentState(timestampNs)
    }

    fun reset() {
        pitchDeg = 0f
        rollDeg = 0f
        accelVariance = 0f
        isStationary = false
        lastTimestampNs = null
        hasOrientationInit = false
        windowWriteIdx = 0
        windowCount = 0
        magnitudeWindow.fill(0f)
        timestampWindow.fill(0L)
    }

    private fun computeWindowVariance(): Float {
        if (windowCount < 2) return 0f
        var sum = 0.0
        for (i in 0 until windowCount) {
            sum += magnitudeWindow[i]
        }
        val mean = sum / windowCount
        var sqSum = 0.0
        for (i in 0 until windowCount) {
            val diff = magnitudeWindow[i] - mean
            sqSum += diff * diff
        }
        return safeFinite((sqSum / windowCount).toFloat(), 0f)
    }

    private fun updateStationaryState() {
        if (isStationary) {
            if (accelVariance > stationaryExitThreshold) {
                isStationary = false
            }
            return
        }

        if (windowCount >= varianceWindowSize && accelVariance < stationaryEnterThreshold) {
            val oldestIdx = windowWriteIdx // Points to oldest element when buffer is full
            val newestIdx = (windowWriteIdx + varianceWindowSize - 1) % varianceWindowSize
            val spanNs = timestampWindow[newestIdx] - timestampWindow[oldestIdx]
            if (spanNs >= stationaryConfirmDurationNs - SAMPLE_JITTER_ALLOWANCE_NS) {
                isStationary = true
            }
        }
    }

    private fun currentState(timestampNs: Long): ImuState = ImuState(
        pitchDeg = safeFinite(pitchDeg, 0f),
        rollDeg = safeFinite(rollDeg, 0f),
        accelVariance = safeFinite(accelVariance, 0f),
        isStationary = isStationary,
        timestampNs = timestampNs
    )

    private fun safeFinite(value: Float, fallback: Float): Float =
        if (value.isFinite()) value else if (fallback.isFinite()) fallback else 0f

    companion object {
        private const val MAX_VALID_DT_SEC = 0.5f
        private const val RAD_TO_DEG = 180.0 / PI
        private const val SAMPLE_JITTER_ALLOWANCE_NS = 25_000_000L // 1.25 samples at 50 Hz
    }
}
