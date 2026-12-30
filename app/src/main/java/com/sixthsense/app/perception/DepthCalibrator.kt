package com.sixthsense.app.perception

import kotlin.math.abs
import kotlin.math.sin

enum class DepthCalibrationMode {
    /** Raw model output is already in metric meters. */
    METRIC_DIRECT,

    /** Raw model output is relative inverse depth (disparity); larger = closer. */
    INVERSE_RELATIVE
}

/**
 * Converts monocular depth model outputs (direct metric or inverse relative disparity)
 * into bounded metric distances in [minMeters, maxMeters], with optional 1-tap ground-plane calibration.
 */
class DepthCalibrator(
    val mode: DepthCalibrationMode = DepthCalibrationMode.INVERSE_RELATIVE,
    scale: Float = DEFAULT_SCALE,
    val shift: Float = DEFAULT_SHIFT,
    val epsilon: Float = DEFAULT_EPSILON,
    val minMeters: Float = MIN_METERS,
    val maxMeters: Float = MAX_METERS
) {
    @Volatile
    var scale: Float = scale.coerceAtLeast(MIN_SCALE)
        private set

    fun toMeters(rawValue: Float): Float {
        if (!rawValue.isFinite()) return maxMeters
        return when (mode) {
            DepthCalibrationMode.METRIC_DIRECT -> rawValue.coerceIn(minMeters, maxMeters)
            DepthCalibrationMode.INVERSE_RELATIVE -> {
                if (rawValue <= 0f) return maxMeters
                val denom = rawValue + epsilon
                if (!denom.isFinite() || denom <= 0f) return maxMeters
                val meters = (scale / denom) + shift
                if (!meters.isFinite()) maxMeters else meters.coerceIn(minMeters, maxMeters)
            }
        }
    }

    /**
     * Calibrates [raw] into pre-allocated [out] with zero heap allocations.
     */
    fun calibrateInPlace(raw: FloatArray, out: FloatArray) {
        val len = minOf(raw.size, out.size)
        for (i in 0 until len) {
            out[i] = toMeters(raw[i])
        }
    }

    /**
     * Dynamically calibrates [scale] from a flat ground-plane observation in the lower zone:
     * `expectedGroundDist = holdHeightMeters / sin(abs(pitchDeg))`
     * `scale = (expectedGroundDist - shift) * (lowerZoneMedianDisparity + epsilon)`.
     *
     * @return Updated scale value, or existing scale if inputs are invalid.
     */
    fun calibrateFromGroundPlane(
        lowerZoneMedianDisparity: Float,
        pitchDeg: Float,
        holdHeightMeters: Float = DEFAULT_HOLD_HEIGHT_METERS
    ): Float {
        if (!lowerZoneMedianDisparity.isFinite() || lowerZoneMedianDisparity <= 0f) return scale
        if (!pitchDeg.isFinite() || abs(pitchDeg) < MIN_PITCH_DEG) return scale
        if (!holdHeightMeters.isFinite() || holdHeightMeters <= 0f) return scale

        val sinTheta = sin(Math.toRadians(abs(pitchDeg).toDouble())).toFloat()
        if (!sinTheta.isFinite() || sinTheta <= 0.05f) return scale

        val expectedGroundDist = holdHeightMeters / sinTheta
        val candidateScale = (expectedGroundDist - shift) * (lowerZoneMedianDisparity + epsilon)
        if (candidateScale.isFinite() && candidateScale > MIN_SCALE) {
            scale = candidateScale
        }
        return scale
    }

    companion object {
        const val DEFAULT_SCALE = 1.25f
        const val DEFAULT_SHIFT = 0.0f
        const val DEFAULT_EPSILON = 0.05f
        const val DEFAULT_HOLD_HEIGHT_METERS = 1.15f
        const val MIN_METERS = 0.2f
        const val MAX_METERS = 10.0f
        private const val MIN_SCALE = 0.05f
        private const val MIN_PITCH_DEG = 5.0f
    }
}
