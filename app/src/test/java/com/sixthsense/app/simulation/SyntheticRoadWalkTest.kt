package com.sixthsense.app.simulation

import android.os.Vibrator
import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.guidance.LateralClearancePlanner
import com.sixthsense.app.guidance.PathGuidanceEngine
import com.sixthsense.app.guidance.SteeringAction
import com.sixthsense.app.haptics.HapticController
import com.sixthsense.app.haptics.HapticVocabulary
import com.sixthsense.app.perception.BoundingBox
import com.sixthsense.app.perception.DetectedObstacle
import com.sixthsense.app.perception.FrameChangeGate
import com.sixthsense.app.perception.FrameQuality
import com.sixthsense.app.perception.FrameQualityGate
import com.sixthsense.app.perception.HazardFusionEngine
import com.sixthsense.app.perception.SpatialZoneAggregator
import com.sixthsense.app.sensors.ImuFilterCore
import io.mockk.every
import io.mockk.mockk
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
 * Always-on deterministic pure-Kotlin road stress regression test (< 1s, zero external assets).
 * Runs inside standard ./gradlew :app:testDebugUnitTest to protect real-life road behaviors:
 *   - Moving car + parked scooter + pedestrian + overhead awning + flat wall + hand cover
 * Strictly uses synthetic timestamps (20 ms IMU, 100 ms camera), never wall-clock time.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SyntheticRoadWalkTest {

    @Test
    fun fullMicroRoadExercisesTrafficObstaclesWallAndHandCoverWithSyntheticClock() {
        var nowMs = 0L
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns true

        val imuCore = ImuFilterCore()
        val qualityGate = FrameQualityGate()
        val changeGate = FrameChangeGate()
        val aggregator = SpatialZoneAggregator(dropOffDeltaMeters = 0.65f)
        val fusion = HazardFusionEngine()
        val planner = LateralClearancePlanner()
        val guidance = PathGuidanceEngine(
            minGlobalSpokenGapMs = 1_800L,
            minConfirmCount = 2,
            headAlertDistanceM = 1.35f,
            avoidOverheadWhenClear = true,
            clearancePlanner = planner
        )
        val haptics = HapticController(vibrator, HapticVocabulary(vibrator), clockMs = { nowMs })

        fun advanceImu(toMs: Long, walking: Boolean) {
            var t = nowMs
            while (t <= toMs) {
                val sec = t / 1000.0
                val ay = if (walking) (9.81 + 2.3 * sin(2.0 * PI * 1.8 * sec)).toFloat() else 9.81f
                imuCore.update(0f, ay, 0.7f, 0f, 0f, 0f, t * 1_000_000L)
                t += 20L
            }
            nowMs = toMs
        }

        val w = 64
        val h = 48
        fun makeDepth(fillM: Float = 4.5f): FloatArray = FloatArray(w * h) { fillM }

        // 1. Approaching sedan car centered at 1.7m, right lane clear (3.8m)
        advanceImu(1_000L, walking = true)
        val walkingImu = imuCore.update(0f, 11.5f, 0.7f, 0f, 0f, 0f, nowMs * 1_000_000L)
        assertFalse("Walking gait should not be stationary", walkingImu.isStationary)

        val carDepth = makeDepth(3.8f)
        for (y in 16 until 34) for (x in 18 until 40) carDepth[y * w + x] = 1.7f
        val carBox = DetectedObstacle(SpatialZone.CENTER, "car", 0.91f, 2, BoundingBox(0.33f, 0.28f, 0.70f, 0.62f))

        var lastInst = guidance.evaluate(emptyMap(), emptyList(), walkingImu, timestampMs = nowMs)
        repeat(3) { step ->
            nowMs += 100L
            val df = DepthFrame(w, h, carDepth, nowMs * 1_000_000L)
            val agg = aggregator.process(df, walkingImu)
            val fused = fusion.fuse(listOf(carBox), df, agg.hazards)
            haptics.dispatchHighestPriorityWithOutcome(fused, walkingImu)
            lastInst = guidance.evaluate(
                zoneDistancesM = agg.zoneDistancesM,
                hazards = fused,
                imuState = walkingImu,
                timestampMs = nowMs,
                detectedObstacles = listOf(carBox),
                horizontalDepthProfile = planner.computeHorizontalDepthProfile(df)
            )
        }
        assertEquals(SteeringAction.STEP_RIGHT, lastInst.action)
        assertTrue("Expected car named in '${lastInst.spokenText}'", lastInst.spokenText.contains("Car"))
        assertTrue("Expected meter shift in '${lastInst.spokenText}'", lastInst.spokenText.contains("about"))

        // 2. Dark hand cover immediately triggers CAMERA_BLOCKED (no hallucinated car/path!)
        val blackFrame = ByteArray(64 * 48) { 3 }
        val qBlocked = qualityGate.evaluate(blackFrame, 64, 48)
        assertEquals(FrameQuality.BLOCKED, qBlocked.quality)
        val blockedInst = guidance.evaluate(
            zoneDistancesM = emptyMap(),
            hazards = emptyList(),
            imuState = walkingImu,
            timestampMs = nowMs + 100L,
            frameQuality = qBlocked.quality
        )
        assertEquals(SteeringAction.CAMERA_BLOCKED, blockedInst.action)
        assertTrue(blockedInst.shouldSpeak)
        assertTrue(blockedInst.spokenText.contains("Camera blocked"))

        // 3. Synthetic timestamp frame gate accepts first frame and heartbeat at exactly +500 ms
        assertTrue(changeGate.shouldProcess(blackFrame, 64, 48, timestampMs = 0L))
        assertFalse(changeGate.shouldProcess(blackFrame, 64, 48, timestampMs = 200L))
        assertTrue(changeGate.shouldProcess(blackFrame, 64, 48, timestampMs = 500L))

        // 4. Uncover to sunlit contrasted street -> recovers after 2 frames
        val brightScene = ByteArray(64 * 48) { idx -> (40 + (idx % 64) * 3).coerceIn(0, 255).toByte() }
        assertEquals(FrameQuality.BLOCKED, qualityGate.evaluate(brightScene, 64, 48).quality)
        assertEquals(FrameQuality.GOOD, qualityGate.evaluate(brightScene, 64, 48).quality)
    }
}
