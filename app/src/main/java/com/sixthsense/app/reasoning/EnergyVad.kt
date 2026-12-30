package com.sixthsense.app.reasoning

import com.sixthsense.app.core.config.AppConfig
import kotlin.math.sqrt

enum class VadDecision {
    CONTINUE,
    STOP_SILENCE,
    STOP_MAX_DURATION,
    STOP_NO_SPEECH
}

/**
 * Pure-Kotlin RMS energy-based Voice Activity Detector (VAD) for 16 kHz mono PCM.
 * Automatically stops capture after trailing silence following speech, on hard max duration,
 * or if the user triggers capture without speaking.
 */
class EnergyVad(
    private val sampleRateHz: Int = AppConfig.ASR_SAMPLE_RATE_HZ,
    private val rmsThreshold: Double = DEFAULT_RMS_THRESHOLD,
    private val trailingSilenceStopMs: Long = DEFAULT_TRAILING_SILENCE_STOP_MS,
    private val maxDurationMs: Long = DEFAULT_MAX_DURATION_MS,
    private val noSpeechTimeoutMs: Long = DEFAULT_NO_SPEECH_TIMEOUT_MS
) {
    private var totalSamples: Long = 0L
    private var trailingSilenceSamples: Long = 0L
    var speechDetected: Boolean = false
        private set

    fun processChunk(samples: ShortArray, count: Int = samples.size): VadDecision {
        val safeCount = count.coerceIn(0, samples.size)
        if (safeCount == 0) return VadDecision.CONTINUE

        val rms = computeRms(samples, safeCount)
        totalSamples += safeCount

        val totalMs = samplesToMs(totalSamples)
        if (totalMs >= maxDurationMs) {
            return VadDecision.STOP_MAX_DURATION
        }

        if (rms >= rmsThreshold) {
            speechDetected = true
            trailingSilenceSamples = 0L
        } else if (speechDetected) {
            trailingSilenceSamples += safeCount
            if (samplesToMs(trailingSilenceSamples) >= trailingSilenceStopMs) {
                return VadDecision.STOP_SILENCE
            }
        } else {
            if (totalMs >= noSpeechTimeoutMs) {
                return VadDecision.STOP_NO_SPEECH
            }
        }

        return VadDecision.CONTINUE
    }

    fun reset() {
        totalSamples = 0L
        trailingSilenceSamples = 0L
        speechDetected = false
    }

    private fun samplesToMs(samples: Long): Long = (samples * 1000L) / sampleRateHz.coerceAtLeast(1)

    companion object {
        const val DEFAULT_RMS_THRESHOLD: Double = 500.0
        const val DEFAULT_TRAILING_SILENCE_STOP_MS: Long = 1_200L
        const val DEFAULT_MAX_DURATION_MS: Long = 6_000L
        const val DEFAULT_NO_SPEECH_TIMEOUT_MS: Long = 3_000L

        fun computeRms(samples: ShortArray, count: Int = samples.size): Double {
            val safeCount = count.coerceIn(0, samples.size)
            if (safeCount == 0) return 0.0
            var sumSq = 0.0
            for (i in 0 until safeCount) {
                val s = samples[i].toDouble()
                sumSq += s * s
            }
            return sqrt(sumSq / safeCount)
        }
    }
}
