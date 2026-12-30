package com.sixthsense.app.reasoning

import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.flow.Flow

/**
 * Orchestrates Layer 2 on-demand scene queries:
 * latest camera frame JPEG + optional offline ASR prompt -> streaming LiteRT-LM VLM response.
 * Falls back gracefully to [AppConfig.DEFAULT_SCENE_QUERY_PROMPT] when ASR is unavailable or detects no speech.
 */
class SceneQueryUseCase(
    private val lmManager: LiteRtLmManager,
    private val latestFrameJpegProvider: () -> ByteArray?,
    private val asrEngine: OfflineAsrEngine? = null
) {
    @Volatile
    var lastResolvedPrompt: String = AppConfig.DEFAULT_SCENE_QUERY_PROMPT
        private set

    /**
     * Executes a scene query using either an explicit prompt, optional offline ASR capture,
     * or the concise pedestrian safety default prompt.
     */
    suspend fun query(
        explicitPrompt: String? = null,
        captureVoiceQuery: Boolean = false
    ): Flow<String> {
        val frameBytes = latestFrameJpegProvider()
        val spokenPrompt = if (explicitPrompt.isNullOrBlank() && captureVoiceQuery && asrEngine != null) {
            when (val result = asrEngine.captureAndTranscribe()) {
                is AsrResult.Success -> result.text
                is AsrResult.NoSpeech, AsrResult.Unavailable, is AsrResult.Error -> null
            }
        } else {
            null
        }
        val finalPrompt = explicitPrompt?.takeIf { it.isNotBlank() }
            ?: spokenPrompt?.takeIf { it.isNotBlank() }
            ?: AppConfig.DEFAULT_SCENE_QUERY_PROMPT

        lastResolvedPrompt = finalPrompt
        return lmManager.streamQuery(imageBytes = frameBytes, prompt = finalPrompt)
    }

    fun cancel() {
        asrEngine?.cancel()
        lmManager.cancelActiveGeneration()
    }
}
