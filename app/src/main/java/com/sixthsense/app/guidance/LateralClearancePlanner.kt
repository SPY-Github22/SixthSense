package com.sixthsense.app.guidance

import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.perception.BoundingBox
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.tan

enum class ClearanceSide {
    LEFT,
    CENTER,
    RIGHT
}

data class LateralPlan(
    val side: ClearanceSide,
    val shiftMeters: Float,
    val stepLabel: String,
    val targetClearanceMeters: Float,
    val clockPosition: Int
)

/**
 * Pure-Kotlin trigonometric lateral clearance planner using a 9-column depth profile
 * across the chest-height walking band (middle 50% height) + optional bounding box geometry.
 *
 * Models a pedestrian shoulder half-width (0.35 m) and typical walking camera horizontal half-FOV (30°).
 */
class LateralClearancePlanner(
    private val halfHorizontalFovDeg: Float = DEFAULT_HALF_HFOV_DEG,
    private val shoulderHalfWidthM: Float = DEFAULT_SHOULDER_HALF_WIDTH_M,
    private val stepLengthMeters: Float = DEFAULT_STEP_LENGTH_M,
    private val columnCount: Int = DEFAULT_COLUMNS
) {
    private val tanHalfHfov: Float = tan(Math.toRadians(halfHorizontalFovDeg.toDouble())).toFloat()

    /**
     * Maps normalized horizontal coordinate [cx] (`0..1`) to an intuitive clock-face position:
     * 10 (far left), 11 (slight left), 12 (dead ahead), 1 (slight right), 2 (far right).
     */
    fun clockPositionFor(cx: Float): Int {
        val x = cx.coerceIn(0f, 1f)
        return when {
            x < 0.18f -> 10
            x < 0.40f -> 11
            x <= 0.60f -> 12
            x <= 0.82f -> 1
            else -> 2
        }
    }

    /**
     * Converts a lateral shift in meters to a natural spoken step description.
     */
    fun formatSteps(shiftMeters: Float): String {
        val m = shiftMeters.coerceAtLeast(0.1f)
        return when {
            m < 0.45f -> "half a step"
            m < 0.90f -> "1 step"
            m < 1.45f -> "2 steps"
            m < 2.00f -> "3 steps"
            else -> "${(m / stepLengthMeters).roundToInt().coerceAtLeast(3)} steps"
        }
    }

    /**
     * Formats distance cleanly: centimeters under 1.0 m, tenths of a meter otherwise.
     */
    fun formatDistance(distanceM: Float): String {
        if (!distanceM.isFinite() || distanceM <= 0f) return "clear"
        return if (distanceM < 1.0f) {
            val cm = ((distanceM * 100f) / 10f).roundToInt() * 10
            "${cm.coerceAtLeast(20)} centimeters"
        } else {
            String.format(Locale.US, "%.1f meters", distanceM)
        }
    }

    /**
     * Computes exact lateral shift (meters + steps) required to clear an obstacle
     * at [distanceM] with optional normalized [boundingBox] toward [preferSide].
     */
    fun computeShiftForBox(
        boundingBox: BoundingBox?,
        distanceM: Float,
        preferSide: ClearanceSide,
        targetClearanceM: Float
    ): LateralPlan {
        val safeDist = distanceM.takeIf { it.isFinite() && it > 0.2f } ?: 1.5f
        val halfVisibleWidthM = safeDist * tanHalfHfov

        val rawShiftM = if (boundingBox != null) {
            val c = boundingBox.clamped()
            val edgeOffsetFromCenter = when (preferSide) {
                ClearanceSide.RIGHT -> (c.xmax - 0.5f).coerceAtLeast(0.05f)
                ClearanceSide.LEFT -> (0.5f - c.xmin).coerceAtLeast(0.05f)
                ClearanceSide.CENTER -> 0f
            }
            edgeOffsetFromCenter * 2f * halfVisibleWidthM + shoulderHalfWidthM
        } else {
            // Without bounding box, assume object spans ~35% of frame width around center
            0.35f * halfVisibleWidthM + shoulderHalfWidthM
        }

        val shiftM = rawShiftM.coerceIn(0.35f, 2.5f)
        val roundedShift = ((shiftM * 10f).roundToInt()) / 10f
        val clock = clockPositionFor(boundingBox?.clamped()?.centerX ?: 0.5f)

        return LateralPlan(
            side = preferSide,
            shiftMeters = roundedShift,
            stepLabel = formatSteps(roundedShift),
            targetClearanceMeters = targetClearanceM,
            clockPosition = clock
        )
    }

    /**
     * Computes a 9-column representative depth profile (15th percentile per column)
     * across the middle 50% vertical walking band of [depthFrame].
     */
    fun computeHorizontalDepthProfile(depthFrame: DepthFrame): FloatArray {
        val w = depthFrame.width
        val h = depthFrame.height
        val meters = depthFrame.meters
        val y0 = (h * 0.25f).toInt().coerceIn(0, h - 1)
        val y1 = (h * 0.75f).toInt().coerceIn(y0 + 1, h)
        val profile = FloatArray(columnCount)
        val scratch = mutableListOf<Float>()

        for (col in 0 until columnCount) {
            val x0 = (col * w) / columnCount
            val x1 = ((col + 1) * w) / columnCount
            scratch.clear()
            for (y in y0 until y1) {
                val rowOff = y * w
                for (x in x0 until x1) {
                    val v = meters[rowOff + x]
                    if (v.isFinite() && v > 0f) scratch.add(v)
                }
            }
            if (scratch.isEmpty()) {
                profile[col] = CLEAR_FALLBACK_M
            } else {
                scratch.sort()
                val idx = ((scratch.size - 1) * 0.15f).toInt().coerceIn(0, scratch.lastIndex)
                profile[col] = scratch[idx]
            }
        }
        return profile
    }

    /**
     * Finds the deepest safe horizontal column outside the center blocked zone,
     * returning a precise [LateralPlan] (side, exact meters, steps, and forward clearance).
     */
    fun planBestOpening(
        depthProfile: FloatArray,
        referenceDistanceM: Float,
        goalBearingDeltaDeg: Float? = null
    ): LateralPlan? {
        if (depthProfile.isEmpty()) return null
        val n = depthProfile.size
        val centerIdx = n / 2

        var bestIdx = -1
        var bestScore = Float.NEGATIVE_INFINITY

        for (i in depthProfile.indices) {
            val d = depthProfile[i]
            if (!d.isFinite() || d < MIN_PASSABLE_CLEARANCE_M) continue
            val colOffset = (i - centerIdx).toFloat() / centerIdx.coerceAtLeast(1)
            val effortPenalty = abs(colOffset) * 0.6f
            val goalBonus = if (goalBearingDeltaDeg != null && goalBearingDeltaDeg.isFinite()) {
                if ((goalBearingDeltaDeg >= 0f && colOffset > 0f) ||
                    (goalBearingDeltaDeg < 0f && colOffset < 0f)
                ) 0.35f else 0f
            } else {
                0f
            }
            val score = d - effortPenalty + goalBonus
            if (score > bestScore) {
                bestScore = score
                bestIdx = i
            }
        }

        if (bestIdx < 0) return null
        val side = when {
            bestIdx < centerIdx -> ClearanceSide.LEFT
            bestIdx > centerIdx -> ClearanceSide.RIGHT
            else -> ClearanceSide.CENTER
        }
        val normShift = abs(bestIdx - centerIdx).toFloat() / n.toFloat()
        val safeDist = referenceDistanceM.takeIf { it.isFinite() && it > 0.2f } ?: 1.5f
        val shiftM = (normShift * 2f * safeDist * tanHalfHfov + shoulderHalfWidthM).coerceIn(0.35f, 2.5f)
        val roundedShift = ((shiftM * 10f).roundToInt()) / 10f
        return LateralPlan(
            side = side,
            shiftMeters = roundedShift,
            stepLabel = formatSteps(roundedShift),
            targetClearanceMeters = depthProfile[bestIdx],
            clockPosition = clockPositionFor((bestIdx + 0.5f) / n.toFloat())
        )
    }

    companion object {
        const val DEFAULT_HALF_HFOV_DEG: Float = 30f
        const val DEFAULT_SHOULDER_HALF_WIDTH_M: Float = 0.35f
        const val DEFAULT_STEP_LENGTH_M: Float = 0.65f
        const val DEFAULT_COLUMNS: Int = 9
        private const val MIN_PASSABLE_CLEARANCE_M: Float = 1.6f
        private const val CLEAR_FALLBACK_M: Float = 10.0f
    }
}
