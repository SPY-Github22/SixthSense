package com.sixthsense.app.reasoning

/**
 * Clean abstraction for offline speech-to-text (sherpa-onnx implementation in Phase 6).
 */
interface OfflineAsrEngine {
    val isAvailable: Boolean

    /**
     * Records or processes a short spoken query offline and returns recognized text,
     * or null if no speech was captured / engine unavailable.
     */
    suspend fun transcribeOnce(maxDurationMs: Long = 4_000L): String?

    fun cancel()
    fun release()
}
