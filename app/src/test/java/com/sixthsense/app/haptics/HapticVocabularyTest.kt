package com.sixthsense.app.haptics

import android.os.Build
import android.os.Vibrator
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone
import io.mockk.every
import io.mockk.mockk
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class HapticVocabularyTest {

    @Test
    fun primitiveSupportedPathUsesCompositionForAllZonesAndTypes() {
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns true

        val vocabulary = HapticVocabulary(vibrator) { Build.VERSION_CODES.S }
        assertTrue(vocabulary.supportsPrimitives)

        for (zone in SpatialZone.entries) {
            for (type in HazardType.entries) {
                val pattern = vocabulary.buildPattern(
                    HazardEvent(zone = zone, type = type, distanceM = 1.2f, confidence = 0.9f, timestampNs = 1L)
                )
                assertNotNull("Expected non-null pattern for $zone/$type", pattern)
                assertTrue("Expected primitives used for $zone/$type", pattern!!.usedPrimitives)
            }
        }
    }

    @Test
    fun fallbackPathUsedOnApi28AndWhenPrimitivesUnsupported() {
        val vibratorApi28 = mockk<Vibrator>(relaxed = true)
        val vocabApi28 = HapticVocabulary(vibratorApi28) { Build.VERSION_CODES.P }
        assertFalse(vocabApi28.supportsPrimitives)

        val patternApi28 = vocabApi28.buildPattern(
            HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 1.0f, 0.9f, 1L)
        )
        assertNotNull(patternApi28)
        assertFalse(patternApi28!!.usedPrimitives)

        val vibratorApi31NoPrim = mockk<Vibrator>(relaxed = true)
        every { vibratorApi31NoPrim.areAllPrimitivesSupported(any(), any(), any()) } returns false
        val vocabApi31Fallback = HapticVocabulary(vibratorApi31NoPrim) { Build.VERSION_CODES.S }
        assertFalse(vocabApi31Fallback.supportsPrimitives)

        val dropOffPattern = vocabApi31Fallback.buildPattern(
            HazardEvent(SpatialZone.LOWER_GROUND, HazardType.DROP_OFF, 1.5f, 0.95f, 2L)
        )
        assertNotNull(dropOffPattern)
        assertFalse(dropOffPattern!!.usedPrimitives)

        val headPattern = vocabApi31Fallback.buildPattern(
            HazardEvent(SpatialZone.UPPER_HEAD, HazardType.HEAD_HEIGHT, 1.3f, 0.95f, 3L)
        )
        assertNotNull(headPattern)
        assertFalse(headPattern!!.usedPrimitives)
    }

    @Test
    fun distanceIntensityCurveAndRangeCutoff() {
        val vibrator = mockk<Vibrator>(relaxed = true)
        every { vibrator.areAllPrimitivesSupported(any(), any(), any()) } returns true
        val vocabulary = HapticVocabulary(vibrator) { Build.VERSION_CODES.S }

        val near = vocabulary.buildPattern(
            HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 0.5f, 0.9f, 1L)
        )!!
        val far = vocabulary.buildPattern(
            HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 2.2f, 0.9f, 2L)
        )!!
        val outOfRange = vocabulary.buildPattern(
            HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 2.6f, 0.9f, 3L)
        )

        assertTrue("Near obstacle scale (${near.scale}) must exceed far (${far.scale})", near.scale > far.scale)
        assertTrue(
            "Near cadence gap (${near.cadenceGapMs}ms) must be shorter (faster) than far (${far.cadenceGapMs}ms)",
            near.cadenceGapMs < far.cadenceGapMs
        )
        assertNull("Distance > 2.5m must emit no pulse", outOfRange)

        // Verify burst counts per horizontal zone
        val left = vocabulary.buildPattern(HazardEvent(SpatialZone.LEFT, HazardType.OBSTACLE, 1.0f, 0.9f, 4L))!!
        val center = vocabulary.buildPattern(HazardEvent(SpatialZone.CENTER, HazardType.OBSTACLE, 1.0f, 0.9f, 5L))!!
        val right = vocabulary.buildPattern(HazardEvent(SpatialZone.RIGHT, HazardType.OBSTACLE, 1.0f, 0.9f, 6L))!!
        assertEquals(1, left.pulseCount)
        assertEquals(2, center.pulseCount)
        assertEquals(3, right.pulseCount)
    }
}
