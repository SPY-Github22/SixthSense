package com.sixthsense.app.perception

import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sin

data class ZoneAggregationResult(
    val hazards: List<HazardEvent>,
    val zoneDistancesM: Map<SpatialZone, Float>
)

/**
 * Aggregates a monocular depth map into 5 non-overlapping spatial zones with:
 * - Pitch-compensated ground-plane drop-off detection in LOWER_GROUND
 * - 3-frame rolling median temporal filtering per zone to suppress flicker
 */
class SpatialZoneAggregator(
    private val maxEnvelopeMeters: Float = AppConfig.MAX_ENVELOPE_METERS,
    private val dropOffDeltaMeters: Float = AppConfig.DROP_OFF_DELTA_METERS,
    private val cameraHeightMeters: Float = AppConfig.CAMERA_MOUNT_HEIGHT_METERS,
    private val halfVerticalFovDeg: Float = DEFAULT_HALF_VERTICAL_FOV_DEG,
    private val medianWindowSize: Int = AppConfig.MEDIAN_FILTER_WINDOW
) {
    private val zoneHistory = SpatialZone.entries.associateWith { ArrayDeque<Float>(medianWindowSize) }
    private val scratchSamples = mutableListOf<Float>()
    private val dropOffDeltaHistory = ArrayDeque<Float>(medianWindowSize)

    fun process(depthFrame: DepthFrame, imuState: ImuState): ZoneAggregationResult {
        val w = depthFrame.width
        val h = depthFrame.height
        val meters = depthFrame.meters

        val topEndY = (h * 0.25f).toInt().coerceAtLeast(1)
        val bottomStartY = (h * 0.75f).toInt().coerceAtMost(h - 1)
        val midStartX = (w * 0.20f).toInt()
        val midEndX = (w * 0.80f).toInt().coerceAtLeast(midStartX + 1)
        val thirdW1 = w / 3
        val thirdW2 = (2 * w) / 3

        val upperRaw = samplePercentile(meters, w, midStartX, 0, midEndX, topEndY, 0.15f)
        val leftRaw = samplePercentile(meters, w, 0, topEndY, thirdW1, bottomStartY, 0.10f)
        val centerRaw = samplePercentile(meters, w, thirdW1, topEndY, thirdW2, bottomStartY, 0.10f)
        val rightRaw = samplePercentile(meters, w, thirdW2, topEndY, w, bottomStartY, 0.10f)
        val lowerObstacleRaw = samplePercentile(meters, w, midStartX, bottomStartY, midEndX, h, 0.10f)
        val lowerGroundDropRaw = sampleDropOffExcess(meters, w, h, midStartX, bottomStartY, midEndX, h, imuState.pitchDeg)

        val upperMed = pushAndMedian(SpatialZone.UPPER_HEAD, upperRaw)
        val leftMed = pushAndMedian(SpatialZone.LEFT, leftRaw)
        val centerMed = pushAndMedian(SpatialZone.CENTER, centerRaw)
        val rightMed = pushAndMedian(SpatialZone.RIGHT, rightRaw)
        val lowerMed = pushAndMedian(SpatialZone.LOWER_GROUND, lowerObstacleRaw)
        val dropExcessMed = pushDropOffAndMedian(lowerGroundDropRaw)

        val hazards = mutableListOf<HazardEvent>()

        if (upperMed.isFinite() && upperMed <= maxEnvelopeMeters) {
            hazards += HazardEvent(
                zone = SpatialZone.UPPER_HEAD,
                type = HazardType.HEAD_HEIGHT,
                distanceM = upperMed,
                confidence = confidenceFor(upperMed),
                timestampNs = depthFrame.timestampNs
            )
        }

        if (leftMed.isFinite() && leftMed <= maxEnvelopeMeters) {
            hazards += HazardEvent(
                zone = SpatialZone.LEFT,
                type = HazardType.OBSTACLE,
                distanceM = leftMed,
                confidence = confidenceFor(leftMed),
                timestampNs = depthFrame.timestampNs
            )
        }

        if (centerMed.isFinite() && centerMed <= maxEnvelopeMeters) {
            hazards += HazardEvent(
                zone = SpatialZone.CENTER,
                type = HazardType.OBSTACLE,
                distanceM = centerMed,
                confidence = confidenceFor(centerMed),
                timestampNs = depthFrame.timestampNs
            )
        }

        if (rightMed.isFinite() && rightMed <= maxEnvelopeMeters) {
            hazards += HazardEvent(
                zone = SpatialZone.RIGHT,
                type = HazardType.OBSTACLE,
                distanceM = rightMed,
                confidence = confidenceFor(rightMed),
                timestampNs = depthFrame.timestampNs
            )
        }

        if (dropExcessMed > dropOffDeltaMeters) {
            val reportedDist = min(lowerMed.takeIf { it.isFinite() } ?: maxEnvelopeMeters, maxEnvelopeMeters)
            hazards += HazardEvent(
                zone = SpatialZone.LOWER_GROUND,
                type = HazardType.DROP_OFF,
                distanceM = reportedDist,
                confidence = (0.7f + 0.3f * ((dropExcessMed - dropOffDeltaMeters) / 0.5f)).coerceIn(0.7f, 1.0f),
                timestampNs = depthFrame.timestampNs
            )
        } else if (lowerMed.isFinite() && lowerMed <= maxEnvelopeMeters) {
            hazards += HazardEvent(
                zone = SpatialZone.LOWER_GROUND,
                type = HazardType.OBSTACLE,
                distanceM = lowerMed,
                confidence = confidenceFor(lowerMed),
                timestampNs = depthFrame.timestampNs
            )
        }

        val zoneDistances = mapOf(
            SpatialZone.UPPER_HEAD to upperMed,
            SpatialZone.LEFT to leftMed,
            SpatialZone.CENTER to centerMed,
            SpatialZone.RIGHT to rightMed,
            SpatialZone.LOWER_GROUND to lowerMed
        )

        return ZoneAggregationResult(hazards = hazards, zoneDistancesM = zoneDistances)
    }

    /**
     * Computes expected flat ground-plane distance along the camera ray at row [y],
     * compensating for hand/device pitch [pitchDeg] (negative = tilted downward).
     */
    fun expectedGroundDistanceM(y: Int, height: Int, pitchDeg: Float): Float {
        if (height <= 0 || !pitchDeg.isFinite()) return Float.POSITIVE_INFINITY
        val halfH = height * 0.5f
        val rayBelowAxisDeg = ((y + 0.5f - halfH) / halfH) * halfVerticalFovDeg
        val downwardPitchDeg = abs(pitchDeg)
        val totalDepressionDeg = downwardPitchDeg + rayBelowAxisDeg
        if (totalDepressionDeg <= MIN_DEPRESSION_ANGLE_DEG) return Float.POSITIVE_INFINITY
        val sinTheta = sin(Math.toRadians(totalDepressionDeg.toDouble())).toFloat()
        return if (sinTheta > 0.01f) cameraHeightMeters / sinTheta else Float.POSITIVE_INFINITY
    }

    fun reset() {
        zoneHistory.values.forEach { it.clear() }
        dropOffDeltaHistory.clear()
    }

    private fun sampleDropOffExcess(
        meters: FloatArray,
        width: Int,
        height: Int,
        startX: Int,
        startY: Int,
        endX: Int,
        endY: Int,
        pitchDeg: Float
    ): Float {
        // Guard: ignore near-horizontal (<5 deg) and upright portrait phone holds (>55 deg where
        // ImuFilterCore measures +70..+90 deg from Z-axis gravity while the rear camera faces forward).
        if (abs(pitchDeg) < MIN_PITCH_FOR_GROUND_CHECK_DEG || abs(pitchDeg) > MAX_PITCH_FOR_GROUND_CHECK_DEG) {
            return 0f
        }

        scratchSamples.clear()
        for (y in startY until endY) {
            val expected = expectedGroundDistanceM(y, height, pitchDeg)
            if (!expected.isFinite() || expected > maxEnvelopeMeters) continue
            val rowOffset = y * width
            for (x in startX until endX) {
                val actual = meters[rowOffset + x]
                if (actual.isFinite() && actual > 0f) {
                    scratchSamples.add(actual - expected)
                }
            }
        }
        if (scratchSamples.isEmpty()) return 0f
        scratchSamples.sort()
        // Use median (50th percentile) so a few far background pixels don't false-trigger DROP_OFF.
        val idx = (scratchSamples.size / 2).coerceIn(0, scratchSamples.lastIndex)
        return scratchSamples[idx]
    }

    private fun samplePercentile(
        meters: FloatArray,
        width: Int,
        startX: Int,
        startY: Int,
        endX: Int,
        endY: Int,
        percentile: Float
    ): Float {
        scratchSamples.clear()
        for (y in startY until endY) {
            val rowOffset = y * width
            for (x in startX until endX) {
                val v = meters[rowOffset + x]
                if (v.isFinite() && v > 0f) {
                    scratchSamples.add(v)
                }
            }
        }
        if (scratchSamples.isEmpty()) return Float.POSITIVE_INFINITY
        scratchSamples.sort()
        val idx = ((scratchSamples.size - 1) * percentile).toInt().coerceIn(0, scratchSamples.lastIndex)
        return scratchSamples[idx]
    }

    private fun pushAndMedian(zone: SpatialZone, value: Float): Float {
        val queue = zoneHistory.getValue(zone)
        if (queue.size >= medianWindowSize) {
            queue.removeFirst()
        }
        queue.addLast(value)
        return medianOf(queue)
    }

    private fun pushDropOffAndMedian(excess: Float): Float {
        if (dropOffDeltaHistory.size >= medianWindowSize) {
            dropOffDeltaHistory.removeFirst()
        }
        dropOffDeltaHistory.addLast(excess)
        return medianOf(dropOffDeltaHistory)
    }

    private fun medianOf(values: Collection<Float>): Float {
        if (values.isEmpty()) return Float.POSITIVE_INFINITY
        val sorted = values.sorted()
        return sorted[sorted.size / 2]
    }

    private fun confidenceFor(distanceM: Float): Float =
        (1f - (distanceM / (maxEnvelopeMeters * 1.5f))).coerceIn(0.5f, 1.0f)

    companion object {
        const val DEFAULT_HALF_VERTICAL_FOV_DEG: Float = 28f
        private const val MIN_DEPRESSION_ANGLE_DEG: Float = 5f
        private const val MIN_PITCH_FOR_GROUND_CHECK_DEG: Float = 5f
        private const val MAX_PITCH_FOR_GROUND_CHECK_DEG: Float = 42f
    }
}
