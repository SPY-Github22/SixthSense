package com.sixthsense.app.reasoning

/**
 * Typed outcome of an offline ASR capture attempt.
 */
sealed class AsrResult {
    data class Success(val text: String, val stopReason: VadDecision) : AsrResult()
    data class NoSpeech(val stopReason: VadDecision = VadDecision.STOP_NO_SPEECH) : AsrResult()
    data object Unavailable : AsrResult()
    data class Error(val message: String) : AsrResult()
}

/**
 * Clean abstraction for offline speech-to-text (sherpa-onnx implementation in Phase 9).
 */
interface OfflineAsrEngine {
    val isAvailable: Boolean

    /**
     * Records or processes a short spoken query offline and returns recognized text,
     * or null if no speech was captured / engine unavailable.
     */
    suspend fun transcribeOnce(maxDurationMs: Long = 6_000L): String?

    /**
     * Structured capture API exposing VAD stop reasons and graceful unavailable state.
     */
    suspend fun captureAndTranscribe(maxDurationMs: Long = 6_000L): AsrResult {
        if (!isAvailable) return AsrResult.Unavailable
        val text = transcribeOnce(maxDurationMs)
        return if (text.isNullOrBlank()) AsrResult.NoSpeech() else AsrResult.Success(text, VadDecision.STOP_SILENCE)
    }

    fun cancel()
    fun release()
}
