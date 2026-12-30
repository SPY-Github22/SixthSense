package com.sixthsense.app.haptics

import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class HapticControllerTest {

    @Test
    fun priorityPreemptionAndCooldownWorkAsSpecified() {
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns true
        val vocabulary = HapticVocabulary(vibrator) { Build.VERSION_CODES.S }

        var nowMs = 0L
        val controller = HapticController(
            vibrator = vibrator,
            vocabulary = vocabulary,
            cooldownMs = 250L,
            clockMs = { nowMs }
        )
        val walking = ImuState(isStationary = false)

        // t = 0ms: LEFT OBSTACLE plays
        nowMs = 0L
        assertTrue(controller.dispatch(HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 1.0f, 0.9f, 0L), walking))

        // t = 100ms: RIGHT OBSTACLE dropped due to 250ms cooldown
        nowMs = 100L
        assertFalse(controller.dispatch(HazardEvent(SpatialZone.RIGHT, HazardType.OBSTACLE, 1.0f, 0.9f, 1L), walking))

        // t = 120ms: DROP_OFF preempts active lower-priority cooldown immediately
        nowMs = 120L
        assertTrue(controller.dispatch(HazardEvent(SpatialZone.LOWER_GROUND, HazardType.DROP_OFF, 1.4f, 0.95f, 2L), walking))

        // t = 370ms: after cooldown passes, LEFT OBSTACLE plays again
        nowMs = 370L
        assertTrue(controller.dispatch(HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 1.5f, 0.9f, 3L), walking))

        verify(exactly = 3) { vibrator.vibrate(any<VibrationEffect>(), any<VibrationAttributes>()) }
    }

    @Test
    fun stationarySuppressesNonCriticalObstaclesButAllowsCriticalHazards() {
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns false
        val vocabulary = HapticVocabulary(vibrator) { Build.VERSION_CODES.S }

        var nowMs = 1000L
        val controller = HapticController(
            vibrator = vibrator,
            vocabulary = vocabulary,
            clockMs = { nowMs }
        )
        val stationary = ImuState(isStationary = true)

        assertFalse(controller.dispatch(HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 1.0f, 0.9f, 0L), stationary))
        assertFalse(controller.dispatch(HazardEvent(SpatialZone.RIGHT, HazardType.OBSTACLE, 1.0f, 0.9f, 1L), stationary))
        assertFalse(controller.dispatch(HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 1.0f, 0.9f, 2L), stationary))
        assertTrue(controller.dispatch(HazardEvent(SpatialZone.UPPER_HEAD, HazardType.HEAD_HEIGHT, 1.0f, 0.95f, 3L), stationary))

        verify(exactly = 1) { vibrator.vibrate(any<VibrationEffect>(), any<VibrationAttributes>()) }
    }
}
