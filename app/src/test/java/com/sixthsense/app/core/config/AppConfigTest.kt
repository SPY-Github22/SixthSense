package com.sixthsense.app.core.config

import com.sixthsense.app.core.model.DepthFrame
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AppConfigTest {

    @Test
    fun defaultSafetyInvariantsHold() {
        assertEquals(2.5f, AppConfig.MAX_ENVELOPE_METERS, 0.0001f)
        assertTrue(AppConfig.TARGET_FPS in 15..20)
        assertTrue(AppConfig.STATIONARY_FPS in 1..4)
        assertTrue(AppConfig.HAPTIC_COOLDOWN_MS >= 250L)
        assertTrue(AppConfig.STATIONARY_VARIANCE_THRESHOLD > 0f)
        assertTrue(AppConfig.STATIONARY_EXIT_HYSTERESIS_THRESHOLD > AppConfig.STATIONARY_VARIANCE_THRESHOLD)
        assertEquals(0.96f, AppConfig.IMU_FILTER_ALPHA, 0.0001f)
        assertEquals(20_000, AppConfig.IMU_SAMPLING_PERIOD_US)
        assertEquals(60_000L, AppConfig.VLM_INACTIVITY_TIMEOUT_MS)
        assertFalse(AppConfig.VLM_MODEL_FILENAME.contains("assets"))
        assertTrue(AppConfig.VLM_MODEL_FILENAME.endsWith(".litertlm"))
    }

    @Test
    fun domainModelsHoldExpectedValues() {
        assertEquals(5, SpatialZone.entries.size)
        assertEquals(3, HazardType.entries.size)

        val event = HazardEvent(
            zone = SpatialZone.CENTER,
            type = HazardType.OBSTACLE,
            distanceM = 1.2f,
            confidence = 0.9f,
            timestampNs = 100L
        )
        assertEquals(SpatialZone.CENTER, event.zone)

        val imu = ImuState(pitchDeg = -10f, rollDeg = 2f, accelVariance = 0.03f, isStationary = true, timestampNs = 200L)
        assertTrue(imu.isStationary)

        val frame = DepthFrame(width = 2, height = 2, meters = floatArrayOf(1f, 2f, 3f, 4f), timestampNs = 300L)
        assertEquals(4, frame.meters.size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun depthFrameRejectsMismatchedBufferSize() {
        DepthFrame(width = 4, height = 4, meters = FloatArray(10), timestampNs = 0L)
    }
}
