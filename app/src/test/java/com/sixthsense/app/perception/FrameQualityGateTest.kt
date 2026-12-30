package com.sixthsense.app.perception

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameQualityGateTest {

    private fun solidY(width: Int, height: Int, luma: Int): ByteArray =
        ByteArray(width * height) { luma.toByte() }

    private fun sceneWithContrast(width: Int, height: Int, minLuma: Int, maxLuma: Int): ByteArray =
        ByteArray(width * height) { idx ->
            val x = idx % width
            val y = idx / width
            val t = ((x + y).toFloat() / (width + height - 2).coerceAtLeast(1))
            (minLuma + (maxLuma - minLuma) * t).toInt().coerceIn(0, 255).toByte()
        }

    @Test
    fun pitchBlackHandCoverTriggersBlockedImmediately() {
        val gate = FrameQualityGate()
        val black = solidY(64, 48, 4)
        val res = gate.evaluate(black, 64, 48)
        assertEquals(FrameQuality.BLOCKED, res.quality)
        assertEquals(FrameQuality.BLOCKED, res.rawQuality)
        assertTrue("Expected meanY < 10, got ${res.meanY}", res.meanY < 10f)
    }

    @Test
    fun uniformSkinOrPalmFlushAgainstLensTriggersBlockedAfterConfirm() {
        val gate = FrameQualityGate(confirmBlockedFrames = 2, confirmFlatBlockedFrames = 3, confirmClearFrames = 2)
        // Bright pinkish-brown uniform palm (luma ~135, tiny +/-2 noise)
        val palm = ByteArray(64 * 48) { idx -> (133 + (idx % 5)).toByte() }

        val first = gate.evaluate(palm, 64, 48)
        assertEquals(FrameQuality.BLOCKED, first.rawQuality)
        assertEquals("First flat frame should wait for confirm", FrameQuality.GOOD, first.quality)

        val second = gate.evaluate(palm, 64, 48)
        assertEquals("Brief 2-frame swipe should not false-trigger BLOCKED", FrameQuality.GOOD, second.quality)

        val third = gate.evaluate(palm, 64, 48)
        assertEquals(FrameQuality.BLOCKED, third.quality)
    }

    @Test
    fun dimRoomWithRealEdgesRemainsGood() {
        val gate = FrameQualityGate()
        val dimHallway = sceneWithContrast(64, 48, minLuma = 12, maxLuma = 90)
        repeat(4) {
            val res = gate.evaluate(dimHallway, 64, 48)
            assertEquals("Dim scene with edges must not trigger occlusion", FrameQuality.GOOD, res.quality)
        }
    }

    @Test
    fun recoversToGoodAfterUncoveringLens() {
        val gate = FrameQualityGate(confirmBlockedFrames = 2, confirmClearFrames = 2)
        val covered = solidY(64, 48, 2)
        val uncovered = sceneWithContrast(64, 48, minLuma = 35, maxLuma = 200)

        assertEquals(FrameQuality.BLOCKED, gate.evaluate(covered, 64, 48).quality)
        // First clear frame confirms raw GOOD but holds BLOCKED for 1 frame hysteresis
        val recover1 = gate.evaluate(uncovered, 64, 48)
        assertEquals(FrameQuality.GOOD, recover1.rawQuality)
        assertEquals(FrameQuality.BLOCKED, recover1.quality)

        val recover2 = gate.evaluate(uncovered, 64, 48)
        assertEquals(FrameQuality.GOOD, recover2.quality)
    }

    @Test
    fun darkLowContrastSceneTriggersTooDark() {
        val gate = FrameQualityGate(confirmBlockedFrames = 2)
        // Two-tone dim scene: mean = 29, std = 12 (above flat std 10, below too-dark std 14)
        val murky = ByteArray(64 * 48) { idx -> if ((idx % 64) < 32) 17.toByte() else 41.toByte() }
        gate.evaluate(murky, 64, 48)
        val second = gate.evaluate(murky, 64, 48)
        assertEquals(FrameQuality.TOO_DARK, second.rawQuality)
        assertEquals(FrameQuality.TOO_DARK, second.quality)
    }
}
