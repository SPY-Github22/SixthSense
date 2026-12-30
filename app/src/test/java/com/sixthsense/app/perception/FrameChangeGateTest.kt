package com.sixthsense.app.perception

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameChangeGateTest {

    @Test
    fun acceptsFirstFrameSkipsIdenticalAndAcceptsHeartbeat() {
        val gate = FrameChangeGate(deltaThreshold = 4.5f, heartbeatIntervalMs = 500L)
        val staticFrame = ByteArray(64 * 48) { 100 }

        assertTrue(gate.shouldProcess(staticFrame, 64, 48, timestampMs = 0L))
        assertFalse(gate.shouldProcess(staticFrame, 64, 48, timestampMs = 55L))
        assertFalse(gate.shouldProcess(staticFrame, 64, 48, timestampMs = 499L))
        assertTrue("Heartbeat at 500ms must pass static frame", gate.shouldProcess(staticFrame, 64, 48, timestampMs = 500L))
    }

    @Test
    fun acceptsFrameWithSignificantSceneDelta() {
        val gate = FrameChangeGate(deltaThreshold = 4.5f, heartbeatIntervalMs = 500L)
        val frameA = ByteArray(64 * 48) { 80 }
        val frameB = ByteArray(64 * 48) { 110 }

        assertTrue(gate.shouldProcess(frameA, 64, 48, timestampMs = 0L))
        assertTrue(gate.shouldProcess(frameB, 64, 48, timestampMs = 50L))
        assertEquals(false, gate.shouldProcess(frameB, 64, 48, timestampMs = 100L))
    }
}
