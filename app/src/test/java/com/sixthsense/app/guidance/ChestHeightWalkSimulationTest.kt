package com.sixthsense.app.guidance

import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.haptics.HapticController
import com.sixthsense.app.haptics.HapticVocabulary
import com.sixthsense.app.perception.SpatialZoneAggregator
import com.sixthsense.app.sensors.ImuFilterCore
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.math.PI
import kotlin.math.sin

/**
 * Full real-life simulation of a blind pedestrian holding the phone at chest height (~1.2m)
 * walking through an unstructured street with obstacles, overhead awning, open drain drop-off,
 * narrow blocked corridor, goal bearing turns, and arrival — verifying BOTH haptics and
 * step-by-step spoken instructions with anti-spam hysteresis.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class ChestHeightWalkSimulationTest {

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
    fun fullStreetWalkScenarioExercisesHapticsGuidanceAndGoalArrival() {
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns true
        var nowMs = 0L
        val haptics = HapticController(
            vibrator = vibrator,
            vocabulary = HapticVocabulary(vibrator),
            clockMs = { nowMs }
        )
        val guidance = PathGuidanceEngine()
        val imuCore = ImuFilterCore()
        val aggregator = SpatialZoneAggregator()
        val spokenLog = mutableListOf<Pair<SteeringAction, String>>()

        fun step(
            deltaMs: Long,
            z: Map<SpatialZone, Float>,
            hazards: List<HazardEvent>,
            imu: ImuState,
            goalDelta: Float? = null,
            goalDist: Float? = null
        ): GuidanceInstruction {
            nowMs += deltaMs
            val inst = guidance.evaluate(z, hazards, imu, goalDelta, goalDist, timestampMs = nowMs)
            if (inst.shouldSpeak) spokenLog += inst.action to inst.spokenText
            haptics.dispatchHighestPriorityWithOutcome(hazards, imu)
            return inst
        }

        // 1. Standing still holding phone at chest height (1.2s static -> stationary)
        var imu = ImuState()
        repeat(60) { i ->
            imu = imuCore.update(0f, 3.8f, 9.0f, 0f, 0f, 0f, i * 20_000_000L)
        }
        assertTrue("User standing still should enter stationary", imu.isStationary)
        val idle = step(100, zones(), emptyList(), imu)
        assertEquals(SteeringAction.HOLD_STATIONARY, idle.action)
        assertFalse(idle.shouldSpeak)

        // 2. Start walking (1.8 Hz vertical gait) -> exits stationary
        for (i in 61..85) {
            val az = (9.0 + 2.5 * sin(2.0 * PI * 1.8 * i * 0.02)).toFloat()
            imu = imuCore.update(0f, 3.8f, az, 0f, 0f, 0f, i * 20_000_000L)
        }
        assertFalse("Walking gait should exit stationary", imu.isStationary)
        val clear = step(500, zones(), emptyList(), imu, goalDelta = 5f, goalDist = 60f)
        assertEquals(SteeringAction.CONTINUE_STRAIGHT, clear.action)
        assertTrue(clear.shouldSpeak)

        // 3. Parked scooter close on LEFT (0.9m) -> Stay right + LEFT haptic
        val leftHazard = HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 0.9f, 0.9f, nowMs * 1_000_000L)
        val s3 = step(400, zones(left = 0.9f), listOf(leftHazard), imu)
        assertEquals(SteeringAction.STEP_RIGHT, s3.action)
        assertTrue(s3.spokenText.contains("right", ignoreCase = true))

        // 4. Pedestrian centered (1.3m), RIGHT is clearer than LEFT -> Step right
        val centerHazard = HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 1.3f, 0.95f, nowMs * 1_000_000L)
        val s4 = step(400, zones(left = 1.6f, center = 1.3f, right = 3.2f), listOf(centerHazard), imu)
        assertEquals(SteeringAction.STEP_RIGHT, s4.action)

        // 5. Low overhanging awning (HEAD_HEIGHT 1.4m):
        //    - When sides are open, steer AROUND for a clear path (do NOT force user to duck!)
        val headHazard = HazardEvent(SpatialZone.UPPER_HEAD, HazardType.HEAD_HEIGHT, 1.4f, 0.95f, nowMs * 1_000_000L)
        val s5a = step(120, zones(upper = 1.4f, left = 3.2f, right = 1.9f), listOf(headHazard), imu)
        assertEquals(SteeringAction.STEP_LEFT, s5a.action)
        assertTrue("Expected clear-path sidestep instead of duck: '${s5a.spokenText}'", s5a.spokenText.contains("left", ignoreCase = true))
        //    - When BOTH sides are blocked too, emit calm DUCK_OVERHEAD ("Watch your head...")
        val s5 = step(120, zones(upper = 1.4f, left = 1.0f, right = 1.0f), listOf(headHazard), imu)
        assertEquals(SteeringAction.DUCK_OVERHEAD, s5.action)
        assertTrue(s5.shouldSpeak)
        assertTrue(s5.spokenText.contains("Watch your head", ignoreCase = true))

        // 6. Open drain drop-off detected via real SpatialZoneAggregator pitch-compensated math
        val tiltedImu = imu.copy(pitchDeg = -22f)
        val chasm = FloatArray(64 * 48) { 4.0f }
        for (y in 36 until 48) {
            val expected = aggregator.expectedGroundDistanceM(y, 48, tiltedImu.pitchDeg)
            for (x in 0 until 64) {
                chasm[y * 64 + x] = expected + 0.6f
            }
        }
        val frame = DepthFrame(64, 48, chasm, nowMs * 1_000_000L)
        var agg = aggregator.process(frame, tiltedImu)
        repeat(2) { agg = aggregator.process(frame, tiltedImu) }
        assertTrue(agg.hazards.any { it.type == HazardType.DROP_OFF })
        val s6 = step(120, agg.zoneDistancesM, agg.hazards, tiltedImu)
        assertEquals(SteeringAction.STOP_DROP_OFF, s6.action)
        assertTrue(s6.shouldSpeak)

        // 7. Narrow blocked corridor (all < 1.2m) -> STOP_BLOCKED
        val s7 = step(400, zones(left = 0.8f, center = 0.9f, right = 0.7f), emptyList(), imu)
        assertEquals(SteeringAction.STOP_BLOCKED, s7.action)

        // 8. Clear path but goal is 45 deg LEFT -> TURN_LEFT_GOAL
        val s8 = step(500, zones(), emptyList(), imu, goalDelta = -45f, goalDist = 40f)
        assertEquals(SteeringAction.TURN_LEFT_GOAL, s8.action)
        assertTrue(s8.spokenText.contains("left", ignoreCase = true))
        assertTrue(s8.spokenText.contains("40 meters"))

        // 9. Equal obstacle clearance tie-breaker prefers goal direction (+35 deg RIGHT)
        val s9 = step(400, zones(left = 3.0f, center = 1.2f, right = 3.0f), listOf(centerHazard), imu, goalDelta = 35f, goalDist = 20f)
        assertEquals(SteeringAction.STEP_RIGHT, s9.action)

        // 10. Arrival at destination (< 3m)
        val s10 = step(400, zones(), emptyList(), imu, goalDelta = 0f, goalDist = 2.0f)
        assertEquals(SteeringAction.ARRIVED_GOAL, s10.action)
        assertTrue(s10.shouldSpeak)

        // Verify vibrator fired real accessibility haptics during the walk
        verify(atLeast = 3) { vibrator.vibrate(any<VibrationEffect>(), any<VibrationAttributes>()) }
    }

    @Test
    fun antiSpamSuppressesRepeatedClearPathAnnouncements() {
        val guidance = PathGuidanceEngine()
        val walking = ImuState(isStationary = false)
        var spokenCount = 0

        // 60 frames over 3 seconds (50ms spacing)
        for (i in 0 until 60) {
            val inst = guidance.evaluate(zones(), emptyList(), walking, timestampMs = i * 50L)
            if (inst.shouldSpeak) spokenCount++
        }
        assertEquals("60 clear frames in 3s should speak exactly ONCE", 1, spokenCount)
    }

    @Test
    fun guidanceNamesExactObstacleAndEstimatesStepsToMove() {
        val guidance = PathGuidanceEngine()
        val walking = ImuState(isStationary = false)
        val chair = com.sixthsense.app.perception.DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "chair",
            confidence = 0.88f,
            classId = 61,
            boundingBox = com.sixthsense.app.perception.BoundingBox(0.35f, 0.35f, 0.80f, 0.65f)
        )
        val inst = guidance.evaluate(
            zoneDistancesM = zones(left = 1.6f, center = 1.3f, right = 3.2f),
            hazards = emptyList(),
            imuState = walking,
            timestampMs = 1_000L,
            detectedObstacles = listOf(chair)
        )
        assertEquals(SteeringAction.STEP_RIGHT, inst.action)
        assertTrue("Expected exact label 'Chair' in '${inst.spokenText}'", inst.spokenText.contains("Chair"))
        assertTrue("Expected step hint '1 step right' in '${inst.spokenText}'", inst.spokenText.contains("1 step right"))

        val wideCar = com.sixthsense.app.perception.DetectedObstacle(
            zone = SpatialZone.CENTER,
            label = "car",
            confidence = 0.92f,
            classId = 2,
            boundingBox = com.sixthsense.app.perception.BoundingBox(0.30f, 0.15f, 0.75f, 0.85f)
        )
        val instCar = guidance.evaluate(
            zoneDistancesM = zones(left = 2.8f, center = 1.8f, right = 2.1f),
            hazards = emptyList(),
            imuState = walking,
            timestampMs = 5_000L,
            detectedObstacles = listOf(wideCar)
        )
        assertEquals(SteeringAction.STEP_LEFT, instCar.action)
        assertTrue("Expected 'Car' in '${instCar.spokenText}'", instCar.spokenText.contains("Car"))
        assertTrue("Expected '2 steps left' in '${instCar.spokenText}'", instCar.spokenText.contains("2 steps left"))
    }
}
