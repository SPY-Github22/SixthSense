package com.sixthsense.app.perception

import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.haptics.HapticController

/**
 * Fuses 2D object detections ([ObstacleDetector]) with monocular metric depth ([DepthFrame])
 * and merges them with 5-zone depth hazards ([SpatialZoneAggregator]).
 *
 * Guarantees:
 * - DROP_OFF and HEAD_HEIGHT hazards retain top priority.
 * - Inner 50% bounding-box median depth isolates objects from background clutter.
 * - Out-of-bounds bounding boxes are clamped safely without IndexOutOfBoundsException.
 */
class HazardFusionEngine(
    private val maxEnvelopeMeters: Float = AppConfig.MAX_ENVELOPE_METERS
) {
    private val scratchDepths = mutableListOf<Float>()

    fun fuse(
        detections: List<DetectedObstacle>,
        depthFrame: DepthFrame,
        zoneHazards: List<HazardEvent>
    ): List<HazardEvent> {
        val fusedByZone = mutableMapOf<SpatialZone, HazardEvent>()

        for (det in detections) {
            val box = det.boundingBox ?: continue
            val medianDepth = sampleInnerBoxMedianDepth(box, depthFrame)
            if (!medianDepth.isFinite() || medianDepth > maxEnvelopeMeters) continue

            val zone = LiteRtObstacleDetector.zoneForCenter(
                cx = box.clamped().centerX,
                cy = box.clamped().centerY
            )
            val hazardType = when (zone) {
                SpatialZone.UPPER_HEAD -> HazardType.HEAD_HEIGHT
                else -> HazardType.OBSTACLE
            }
            val classBoost = if (det.label in LiteRtObstacleDetector.HIGH_PRIORITY_CLASSES) 0.1f else 0.0f
            val confidence = (det.confidence * 0.7f + 0.25f + classBoost).coerceIn(0.6f, 1.0f)

            val candidate = HazardEvent(
                zone = zone,
                type = hazardType,
                distanceM = medianDepth,
                confidence = confidence,
                timestampNs = depthFrame.timestampNs
            )
            val existing = fusedByZone[zone]
            if (existing == null || candidate.distanceM < existing.distanceM) {
                fusedByZone[zone] = candidate
            }
        }

        val merged = mutableListOf<HazardEvent>()

        // 1. Always preserve critical DROP_OFF and HEAD_HEIGHT hazards from SpatialZoneAggregator.
        val criticalFromZones = zoneHazards.filter {
            it.type == HazardType.DROP_OFF || it.type == HazardType.HEAD_HEIGHT
        }
        merged += criticalFromZones

        // 2. For LEFT/CENTER/RIGHT/LOWER_GROUND OBSTACLEs, let higher-confidence fused detections override.
        val zoneObstaclesByZone = zoneHazards
            .filter { it.type == HazardType.OBSTACLE }
            .associateBy { it.zone }

        val allZones = (zoneObstaclesByZone.keys + fusedByZone.keys).toSet()
        for (zone in allZones) {
            val fused = fusedByZone[zone]
            val generic = zoneObstaclesByZone[zone]
            when {
                fused != null && generic == null -> merged += fused
                fused == null && generic != null -> merged += generic
                fused != null && generic != null -> {
                    // Prefer fused object detection when confidence >= generic or it is closer
                    merged += if (fused.confidence >= generic.confidence || fused.distanceM < generic.distanceM) {
                        fused
                    } else {
                        generic
                    }
                }
            }
        }

        return merged.sortedWith(
            compareByDescending<HazardEvent> { HapticController.priorityOf(it) }
                .thenBy { it.distanceM }
        )
    }

    /**
     * Computes median depth inside the inner 50% width/height of [box] (clamped to `[0, 1]`).
     */
    fun sampleInnerBoxMedianDepth(box: BoundingBox, depthFrame: DepthFrame): Float {
        val c = box.clamped()
        if (c.width <= 0f || c.height <= 0f) return Float.POSITIVE_INFINITY

        val innerXMin = c.xmin + c.width * 0.25f
        val innerXMax = c.xmax - c.width * 0.25f
        val innerYMin = c.ymin + c.height * 0.25f
        val innerYMax = c.ymax - c.height * 0.25f

        val maxX = depthFrame.width - 1
        val maxY = depthFrame.height - 1

        val x0 = (innerXMin * maxX).toInt().coerceIn(0, maxX)
        val x1 = (innerXMax * maxX).toInt().coerceIn(x0, maxX)
        val y0 = (innerYMin * maxY).toInt().coerceIn(0, maxY)
        val y1 = (innerYMax * maxY).toInt().coerceIn(y0, maxY)

        scratchDepths.clear()
        val meters = depthFrame.meters
        val w = depthFrame.width
        for (y in y0..y1) {
            val rowOffset = y * w
            for (x in x0..x1) {
                val d = meters[rowOffset + x]
                if (d.isFinite() && d > 0f) {
                    scratchDepths.add(d)
                }
            }
        }
        if (scratchDepths.isEmpty()) return Float.POSITIVE_INFINITY
        scratchDepths.sort()
        return scratchDepths[scratchDepths.size / 2]
    }
}
