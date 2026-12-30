package com.sixthsense.app.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class ImuFilterCoreTest {

    private val stepNs = 20_000_000L // 50 Hz

    @Test
    fun levelDeviceConvergesToZeroAndStationary() {
        val core = ImuFilterCore()
        var ts = 1_000_000_000L
        var state = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, ts)

        repeat(99) {
            ts += stepNs
            state = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, ts)
        }

        assertEquals(0f, state.pitchDeg, 0.5f)
        assertEquals(0f, state.rollDeg, 0.5f)
        assertTrue("Expected device to be stationary after 100 static samples", state.isStationary)
    }

    @Test
    fun pitchTiltAccuracyWithinTolerance() {
        val core = ImuFilterCore()
        val tiltRad = Math.toRadians(30.0)
        val ay = (9.81 * sin(tiltRad)).toFloat()
        val az = (9.81 * cos(tiltRad)).toFloat()

        var ts = 0L
        var state = core.update(0f, ay, az, 0f, 0f, 0f, ts)
        repeat(150) {
            ts += stepNs
            state = core.update(0f, ay, az, 0f, 0f, 0f, ts)
        }

        assertEquals(30f, state.pitchDeg, 1.5f)
        assertEquals(0f, state.rollDeg, 1.5f)
    }

    @Test
    fun walkingGaitTransitionsStationaryAndRecoversWithHysteresis() {
        val core = ImuFilterCore()
        var ts = 0L
        var state = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, ts)

        // Establish stationary state (1.5s static)
        repeat(75) {
            ts += stepNs
            state = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, ts)
        }
        assertTrue("Precondition: should be stationary before walking", state.isStationary)

        // Feed synthetic 1.8 Hz sinusoidal vertical acceleration (±2.5 m/s²) for < 0.5s (25 samples)
        var exitedAtSample = -1
        for (i in 1..25) {
            ts += stepNs
            val tSec = i * 0.02
            val az = (9.81 + 2.5 * sin(2.0 * PI * 1.8 * tSec)).toFloat()
            state = core.update(0f, 0f, az, 0f, 0f, 0f, ts)
            if (!state.isStationary && exitedAtSample == -1) {
                exitedAtSample = i
            }
        }
        assertTrue("Expected exit from stationary within 0.5s (25 samples), got $exitedAtSample", exitedAtSample in 1..25)
        assertFalse(state.isStationary)

        // Feed 1.5s (75 samples) of static samples -> should return to stationary
        repeat(75) {
            ts += stepNs
            state = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, ts)
        }
        assertTrue("Expected return to stationary after 1.5s static samples", state.isStationary)
    }

    @Test
    fun nanAndTimestampSpikesRemainFiniteAndDoNotThrow() {
        val core = ImuFilterCore()
        val s1 = core.update(0f, 0f, 9.81f, 0f, 0f, 0f, 1_000_000_000L)
        assertTrue(s1.pitchDeg.isFinite() && s1.rollDeg.isFinite())

        // dt = 0
        val s2 = core.update(0f, 1f, 9.75f, 0.5f, 0.2f, 0f, 1_000_000_000L)
        assertTrue(s2.pitchDeg.isFinite() && s2.rollDeg.isFinite())

        // dt = -100s
        val s3 = core.update(0f, 1f, 9.75f, 0.5f, 0.2f, 0f, 1_000_000_000L - 100_000_000_000L)
        assertTrue(s3.pitchDeg.isFinite() && s3.rollDeg.isFinite())

        // dt = +10s
        val s4 = core.update(0f, 1f, 9.75f, 5f, -5f, 0f, 11_000_000_000L)
        assertTrue(s4.pitchDeg.isFinite() && s4.rollDeg.isFinite())

        // NaN inputs
        val s5 = core.update(Float.NaN, Float.NaN, 9.81f, Float.NaN, 0f, Float.POSITIVE_INFINITY, 11_020_000_000L)
        assertTrue(s5.pitchDeg.isFinite() && s5.rollDeg.isFinite() && s5.accelVariance.isFinite())
    }
}
