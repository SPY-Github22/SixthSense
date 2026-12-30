package com.sixthsense.app.perception

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DepthCalibratorTest {

    @Test
    fun inverseRelativeIsMonotonicAndHandlesInvalidInputsSafely() {
        val calibrator = DepthCalibrator(
            mode = DepthCalibrationMode.INVERSE_RELATIVE,
            scale = 1.25f,
            shift = 0f,
            epsilon = 0.05f
        )

        val close = calibrator.toMeters(1.2f)
        val mid = calibrator.toMeters(0.6f)
        val far = calibrator.toMeters(0.2f)
        assertTrue("Expected larger disparity -> closer meters ($close < $mid < $far)", close < mid && mid < far)

        // Zero, negative, NaN, Infinity must return finite bounded maxMeters
        for (bad in listOf(0f, -0.5f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            val result = calibrator.toMeters(bad)
            assertTrue("Expected finite result for $bad, got $result", result.isFinite())
            assertEquals(DepthCalibrator.MAX_METERS, result, 0.001f)
        }
    }

    @Test
    fun calibrateFromGroundPlaneMatchesTrigonometricExpectation() {
        val calibrator = DepthCalibrator(mode = DepthCalibrationMode.INVERSE_RELATIVE)
        calibrator.calibrateFromGroundPlane(
            lowerZoneMedianDisparity = 0.5f,
            pitchDeg = -30f,
            holdHeightMeters = 1.15f
        )
        // Expected: 1.15 / sin(30°) = 2.30m
        val calibrated = calibrator.toMeters(0.5f)
        assertEquals(2.30f, calibrated, 0.05f)
    }
}
