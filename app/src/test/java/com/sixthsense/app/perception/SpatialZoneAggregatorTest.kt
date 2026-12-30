package com.sixthsense.app.perception

import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpatialZoneAggregatorTest {

    private val width = 64
    private val height = 48

    private fun buildDepthFrame(fill: Float = 4.0f, block: (FloatArray) -> Unit = {}): DepthFrame {
        val meters = FloatArray(width * height) { fill }
        block(meters)
        return DepthFrame(width, height, meters, timestampNs = 1_000_000L)
    }

    private fun fillRect(arr: FloatArray, x0: Int, y0: Int, x1: Int, y1: Int, value: Float) {
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                arr[y * width + x] = value
            }
        }
    }

    @Test
    fun fiveZoneSpatialIsolationDetectsExactZoneAndType() {
        val cases = listOf(
            Triple(SpatialZone.UPPER_HEAD, HazardType.HEAD_HEIGHT) { arr: FloatArray -> fillRect(arr, 24, 2, 40, 10, 1.0f) },
            Triple(SpatialZone.LEFT, HazardType.OBSTACLE) { arr: FloatArray -> fillRect(arr, 2, 18, 16, 30, 1.0f) },
            Triple(SpatialZone.CENTER, HazardType.OBSTACLE) { arr: FloatArray -> fillRect(arr, 25, 18, 39, 30, 1.0f) },
            Triple(SpatialZone.RIGHT, HazardType.OBSTACLE) { arr: FloatArray -> fillRect(arr, 48, 18, 62, 30, 1.0f) },
            Triple(SpatialZone.LOWER_GROUND, HazardType.OBSTACLE) { arr: FloatArray -> fillRect(arr, 24, 38, 40, 46, 1.0f) }
        )

        val levelImu = ImuState(pitchDeg = 0f)

        for ((expectedZone, expectedType, painter) in cases) {
            val aggregator = SpatialZoneAggregator()
            val frame = buildDepthFrame(fill = 4.0f, block = painter)
            // Feed 3 identical frames so median settles
            var result = aggregator.process(frame, levelImu)
            repeat(2) { result = aggregator.process(frame, levelImu) }

            assertEquals("Expected exactly 1 hazard for $expectedZone, got ${result.hazards}", 1, result.hazards.size)
            assertEquals(expectedZone, result.hazards[0].zone)
            assertEquals(expectedType, result.hazards[0].type)
            assertEquals(1.0f, result.hazards[0].distanceM, 0.05f)
        }
    }

    @Test
    fun pitchCompensatedDropOffRejectsFlatSlopedFloorAndFlagsChasm() {
        val aggregator = SpatialZoneAggregator()
        val imu = ImuState(pitchDeg = -20f)

        // Flat sloped ground plane matching expected ray distances at pitch = -20°
        val flatFloor = buildDepthFrame(fill = 4.0f) { arr ->
            for (y in 36 until height) {
                val expected = aggregator.expectedGroundDistanceM(y, height, imu.pitchDeg)
                for (x in 0 until width) {
                    arr[y * width + x] = expected
                }
            }
        }

        var result = aggregator.process(flatFloor, imu)
        repeat(2) { result = aggregator.process(flatFloor, imu) }
        assertTrue(
            "Flat sloped floor at pitch=-20° must NOT emit DROP_OFF, got ${result.hazards}",
            result.hazards.none { it.type == HazardType.DROP_OFF }
        )

        // Inject +0.5m sudden depth chasm in LOWER_GROUND
        val chasmFloor = buildDepthFrame(fill = 4.0f) { arr ->
            for (y in 36 until height) {
                val expected = aggregator.expectedGroundDistanceM(y, height, imu.pitchDeg)
                for (x in 0 until width) {
                    arr[y * width + x] = expected + 0.5f
                }
            }
        }
        repeat(3) { result = aggregator.process(chasmFloor, imu) }
        assertTrue(
            "Sudden +0.5m chasm must emit DROP_OFF, got ${result.hazards}",
            result.hazards.any { it.zone == SpatialZone.LOWER_GROUND && it.type == HazardType.DROP_OFF }
        )
    }

    @Test
    fun threeFrameMedianRejectsSingleFrameFlickerAndEmitsTrueMedian() {
        val aggregator = SpatialZoneAggregator()
        val imu = ImuState(pitchDeg = 0f)

        // Feed [4.0, 0.8, 4.0] in CENTER -> median is 4.0 -> NO hazard
        aggregator.process(buildDepthFrame(4.0f), imu)
        aggregator.process(buildDepthFrame(4.0f) { fillRect(it, 24, 18, 40, 30, 0.8f) }, imu)
        val flickerResult = aggregator.process(buildDepthFrame(4.0f), imu)
        assertFalse(
            "Single-frame flicker [4.0, 0.8, 4.0] must NOT trigger hazard",
            flickerResult.hazards.any { it.zone == SpatialZone.CENTER }
        )

        // Feed [0.8, 0.9, 0.85] in CENTER -> median is 0.85 -> emits CENTER OBSTACLE at 0.85m
        val agg2 = SpatialZoneAggregator()
        agg2.process(buildDepthFrame(4.0f) { fillRect(it, 24, 18, 40, 30, 0.8f) }, imu)
        agg2.process(buildDepthFrame(4.0f) { fillRect(it, 24, 18, 40, 30, 0.9f) }, imu)
        val steadyResult = agg2.process(buildDepthFrame(4.0f) { fillRect(it, 24, 18, 40, 30, 0.85f) }, imu)

        val centerHazard = steadyResult.hazards.firstOrNull { it.zone == SpatialZone.CENTER }
        assertTrue("Expected CENTER OBSTACLE hazard", centerHazard != null && centerHazard.type == HazardType.OBSTACLE)
        assertEquals(0.85f, centerHazard!!.distanceM, 0.01f)
    }

    @Test
    fun uprightPortraitChestHoldDoesNotFalseTriggerDropOff() {
        val aggregator = SpatialZoneAggregator()
        // Real portrait phone hold: gravity along +Y yields pitchDeg ~ +82 deg in ImuFilterCore
        val uprightImu = ImuState(pitchDeg = 82f)
        val roomDepth = buildDepthFrame(fill = 3.2f)

        var result = aggregator.process(roomDepth, uprightImu)
        repeat(4) { result = aggregator.process(roomDepth, uprightImu) }

        assertFalse(
            "Upright portrait hold (pitch=+82°) must NOT false-trigger DROP_OFF, got ${result.hazards}",
            result.hazards.any { it.type == HazardType.DROP_OFF }
        )
    }
}
