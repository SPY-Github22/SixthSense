package com.sixthsense.app.guidance

import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.perception.BoundingBox
import com.sixthsense.app.perception.DetectedObstacle
import com.sixthsense.app.perception.FrameQuality
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PrecisionGuidanceTest {

    private fun zones(
        upper: Float = 4.0f,
        left: Float = 4.0f,
        center: Float = 4.0f,
        right: Float = 4.0f,
        lower: Float = 4.0f
    ): Map<SpatialZone, Float> = mapOf(
        SpatialZone.UPPER_HEAD to upper,
        SpatialZone.LEFT to left,
        SpatialZone.CENTER to center,
        SpatialZone.RIGHT to right,
        SpatialZone.LOWER_GROUND to lower
    )

    @Test
    fun clockFaceDistanceAndStepFormattingArePrecise() {
        val planner = LateralClearancePlanner()
        assertEquals(10, planner.clockPositionFor(0.10f))
        assertEquals(11, planner.clockPositionFor(0.30f))
        assertEquals(12, planner.clockPositionFor(0.50f))
        assertEquals(1, planner.clockPositionFor(0.70f))
        assertEquals(2, planner.clockPositionFor(0.90f))

        assertEquals("80 centimeters", planner.formatDistance(0.82f))
        assertEquals("1.3 meters", planner.formatDistance(1.32f))

        assertEquals("half a step", planner.formatSteps(0.35f))
        assertEquals("1 step", planner.formatSteps(0.65f))
        assertEquals("2 steps", planner.formatSteps(1.20f))
    }

    @Test
    fun nineColumnProfileFindsWidestOpeningOutsideCenter() {
        val planner = LateralClearancePlanner(columnCount = 9)
        val w = 90
        val h = 40
        val meters = FloatArray(w * h) { 1.1f }
        // Carve a deep clear corridor on columns 6..8 (right side)
        for (y in 10 until 30) {
            for (x in 60 until 90) {
                meters[y * w + x] = 4.2f
            }
        }
        val frame = DepthFrame(w, h, meters, timestampNs = 0L)
        val profile = planner.computeHorizontalDepthProfile(frame)
        val plan = planner.planBestOpening(profile, referenceDistanceM = 1.2f)
        assertNotNull(plan)
        assertEquals(ClearanceSide.RIGHT, plan!!.side)
        assertTrue("Expected deep clearance > 3.5m, got ${plan.targetClearanceMeters}", plan.targetClearanceMeters > 3.5f)
        assertTrue("Expected positive shift meters, got ${plan.shiftMeters}", plan.shiftMeters >= 0.4f)
    }

    @Test
    fun emitsClockPositionExactObjectMetersStepsClearanceAndFollowUp() {
        val guidance = PathGuidanceEngine()
        val walking = ImuState(isStationary = false)
        val chair = DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "chair",
            confidence = 0.90f,
            classId = 61,
            boundingBox = BoundingBox(ymin = 0.35f, xmin = 0.35f, ymax = 0.80f, xmax = 0.65f)
        )
        val inst = guidance.evaluate(
            zoneDistancesM = zones(left = 1.5f, center = 1.3f, right = 3.4f),
            hazards = emptyList(),
            imuState = walking,
            goalBearingDeltaDeg = 30f,
            goalDistanceM = 45f,
            timestampMs = 1_000L,
            detectedObstacles = listOf(chair),
            activeGoalLabel = "MG Road Metro"
        )
        assertEquals(SteeringAction.STEP_RIGHT, inst.action)
        val t = inst.spokenText
        assertTrue("Expected object 'Chair' in '$t'", t.contains("Chair"))
        assertTrue("Expected clock '12 o'clock' in '$t'", t.contains("12 o'clock"))
        assertTrue("Expected distance '1.3 meters' in '$t'", t.contains("1.3 meters"))
        assertTrue("Expected step instruction in '$t'", t.contains("step"))
        assertTrue("Expected meter shift 'about' in '$t'", t.contains("about"))
        assertTrue("Expected destination clearance 'clear for' in '$t'", t.contains("clear for"))
        assertTrue("Expected goal follow-up 'MG Road Metro' in '$t'", t.contains("MG Road Metro"))
    }

    @Test
    fun closeObstacleUsesConciseUrgentPhrasingAndFiltersIndoorHallucinations() {
        val guidance = PathGuidanceEngine()
        val walking = ImuState(isStationary = false)
        val fakeBed = DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "bed",
            confidence = 0.75f,
            classId = 64,
            boundingBox = BoundingBox(0.30f, 0.30f, 0.80f, 0.70f)
        )
        val inst = guidance.evaluate(
            zoneDistancesM = zones(left = 1.4f, center = 1.1f, right = 2.8f),
            hazards = emptyList(),
            imuState = walking,
            timestampMs = 1_000L,
            detectedObstacles = listOf(fakeBed)
        )
        assertEquals(SteeringAction.STEP_RIGHT, inst.action)
        val words = inst.spokenText.split(Regex("\\s+")).count { it.isNotBlank() }
        assertTrue("Expected outdoor fallback 'Obstacle' (not 'Bed') in '${inst.spokenText}'", inst.spokenText.contains("Obstacle") && !inst.spokenText.contains("Bed", ignoreCase = true))
        assertTrue("Expected concise urgent phrasing <= 10 words, got $words: '${inst.spokenText}'", words <= 10)
    }

    @Test
    fun cameraBlockedAndTooDarkPreemptStationaryAndRandomGuidance() {
        val guidance = PathGuidanceEngine(minGlobalSpokenGapMs = 1_800L, minConfirmCount = 2)
        val stationary = ImuState(isStationary = true)

        val blocked = guidance.evaluate(
            zoneDistancesM = zones(center = 1.1f),
            hazards = emptyList(),
            imuState = stationary,
            timestampMs = 1_000L,
            frameQuality = FrameQuality.BLOCKED
        )
        assertEquals(SteeringAction.CAMERA_BLOCKED, blocked.action)
        assertTrue(blocked.shouldSpeak)
        assertTrue("Expected uncover prompt in '${blocked.spokenText}'", blocked.spokenText.contains("Camera blocked"))

        val repeatSoon = guidance.evaluate(
            zoneDistancesM = emptyMap(),
            hazards = emptyList(),
            imuState = stationary,
            timestampMs = 2_000L,
            frameQuality = FrameQuality.BLOCKED
        )
        assertEquals(SteeringAction.CAMERA_BLOCKED, repeatSoon.action)
        assertFalse("Should not spam CAMERA_BLOCKED inside 5s cooldown", repeatSoon.shouldSpeak)

        val repeatLater = guidance.evaluate(
            zoneDistancesM = emptyMap(),
            hazards = emptyList(),
            imuState = stationary,
            timestampMs = 6_500L,
            frameQuality = FrameQuality.TOO_DARK
        )
        assertEquals(SteeringAction.CAMERA_BLOCKED, repeatLater.action)
        assertTrue(repeatLater.shouldSpeak)
        assertTrue("Expected low-light prompt in '${repeatLater.spokenText}'", repeatLater.spokenText.contains("Too dark"))
    }
}
