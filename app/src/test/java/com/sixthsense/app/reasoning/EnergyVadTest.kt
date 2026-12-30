package com.sixthsense.app.reasoning

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class EnergyVadTest {

    private val sampleRate = 16_000
    private val chunkSize = 1_600 // 100 ms per chunk

    private fun speechChunk(amplitude: Double = 8000.0): ShortArray = ShortArray(chunkSize) { i ->
        (amplitude * sin(2.0 * PI * 440.0 * i / sampleRate)).toInt().toShort()
    }

    private fun silenceChunk(): ShortArray = ShortArray(chunkSize)

    @Test
    fun speechThenSilenceStopsAfter1200msTrailingSilence() {
        val vad = EnergyVad(sampleRateHz = sampleRate)

        // 500 ms speech (5 x 100ms chunks)
        repeat(5) {
            assertEquals(VadDecision.CONTINUE, vad.processChunk(speechChunk()))
        }
        assertTrue(vad.speechDetected)

        // 1100 ms silence -> still CONTINUE
        repeat(11) {
            assertEquals(VadDecision.CONTINUE, vad.processChunk(silenceChunk()))
        }

        // At 1200 ms silence -> STOP_SILENCE
        assertEquals(VadDecision.STOP_SILENCE, vad.processChunk(silenceChunk()))
    }

    @Test
    fun continuousSpeechStopsAt6000msMaxDuration() {
        val vad = EnergyVad(sampleRateHz = sampleRate)
        var decision = VadDecision.CONTINUE
        var elapsedMs = 0

        for (i in 1..65) {
            decision = vad.processChunk(speechChunk())
            elapsedMs = i * 100
            if (decision != VadDecision.CONTINUE) break
        }

        assertEquals(VadDecision.STOP_MAX_DURATION, decision)
        assertEquals(6_000, elapsedMs)
    }

    @Test
    fun pureSilenceEmitsStopNoSpeechCleanly() {
        val vad = EnergyVad(sampleRateHz = sampleRate)
        var decision = VadDecision.CONTINUE

        for (i in 1..35) {
            decision = vad.processChunk(silenceChunk())
            if (decision != VadDecision.CONTINUE) break
        }

        assertEquals(VadDecision.STOP_NO_SPEECH, decision)
        assertFalse(vad.speechDetected)
    }
}
