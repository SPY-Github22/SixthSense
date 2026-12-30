package com.sixthsense.app.perception

import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HazardFusionEngineTest {

    private val width = 64
    private val height = 48

    private fun depthWithCenterObject(objDepthM: Float, bgDepthM: Float = 4.5f): DepthFrame {
        val meters = FloatArray(width * height) { bgDepthM }
        for (y in 18..30) {
            for (x in 24..40) {
                meters[y * width + x] = objDepthM
            }
        }
        return DepthFrame(width, height, meters, timestampNs = 123L)
    }

    @Test
    fun centerBoundingBoxUsesInnerFiftyPercentMedianDepth() {
        val engine = HazardFusionEngine()
        val depthFrame = depthWithCenterObject(objDepthM = 1.4f, bgDepthM = 4.5f)
        val detection = DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "person",
            confidence = 0.85f,
            classId = 0,
            boundingBox = BoundingBox(ymin = 0.3f, xmin = 0.35f, ymax = 0.7f, xmax = 0.65f)
        )

        val fused = engine.fuse(listOf(detection), depthFrame, zoneHazards = emptyList())
        assertEquals(1, fused.size)
        assertEquals(SpatialZone.CENTER, fused[0].zone)
        assertEquals(HazardType.OBSTACLE, fused[0].type)
        assertEquals(1.4f, fused[0].distanceM, 0.05f)
        assertTrue("Expected boosted high confidence >= 0.85, got ${fused[0].confidence}", fused[0].confidence >= 0.85f)
    }

    @Test
    fun dropOffOutranksCenterObstacleDetection() {
        val engine = HazardFusionEngine()
        val depthFrame = depthWithCenterObject(objDepthM = 1.2f)
        val detection = DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "car",
            confidence = 0.95f,
            classId = 2,
            boundingBox = BoundingBox(ymin = 0.3f, xmin = 0.35f, ymax = 0.7f, xmax = 0.65f)
        )
        val dropOff = HazardEvent(
            zone = SpatialZone.LOWER_GROUND,
            type = HazardType.DROP_OFF,
            distanceM = 1.8f,
            confidence = 0.9f,
            timestampNs = 123L
        )

        val fused = engine.fuse(listOf(detection), depthFrame, zoneHazards = listOf(dropOff))
        assertTrue(fused.size >= 2)
        assertEquals(HazardType.DROP_OFF, fused[0].type)
        assertEquals(SpatialZone.LOWER_GROUND, fused[0].zone)
    }

    @Test
    fun outOfBoundsBoundingBoxCoordinatesClampSafely() {
        val engine = HazardFusionEngine()
        val depthFrame = depthWithCenterObject(objDepthM = 1.5f)
        val oobBox = BoundingBox(ymin = -0.5f, xmin = -1.2f, ymax = 2.0f, xmax = 3.5f)
        val detection = DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "bus",
            confidence = 0.8f,
            classId = 5,
            boundingBox = oobBox
        )

        val fused = engine.fuse(listOf(detection), depthFrame, zoneHazards = emptyList())
        // Must never throw IndexOutOfBoundsException
        assertTrue(fused.isEmpty() || fused.all { it.distanceM.isFinite() })
    }
}
