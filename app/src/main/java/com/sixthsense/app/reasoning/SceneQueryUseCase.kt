package com.sixthsense.app.reasoning

import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.flow.onStart

/**
 * Orchestrates Layer 2 on-demand scene queries:
 * latest camera frame JPEG + optional offline ASR prompt -> streaming LiteRT-LM VLM response.
 * Falls back immediately (0 ms delay) to [AppConfig.DEFAULT_SCENE_QUERY_PROMPT] when ASR is unavailable.
 */
class SceneQueryUseCase(
    private val lmManager: LiteRtLmManager,
    private val latestFrameJpegProvider: () -> ByteArray?,
    private val asrEngine: OfflineAsrEngine? = null,
    private val logger: (String) -> Unit = {}
) {
    @Volatile
    var lastResolvedPrompt: String = AppConfig.DEFAULT_SCENE_QUERY_PROMPT
        private set

    @Volatile
    var lastAsrMs: Long = 0L
        private set

    suspend fun query(
        explicitPrompt: String? = null,
        captureVoiceQuery: Boolean = false
    ): Flow<String> {
        val queryStartNs = System.nanoTime()
        val imagePrepStartNs = System.nanoTime()
        val frameBytes = latestFrameJpegProvider()
        val imagePrepMs = (System.nanoTime() - imagePrepStartNs) / 1_000_000L

        val asrStartNs = System.nanoTime()
        val spokenPrompt = if (explicitPrompt.isNullOrBlank() && captureVoiceQuery && asrEngine?.isAvailable == true) {
            when (val result = asrEngine.captureAndTranscribe()) {
                is AsrResult.Success -> result.text
                is AsrResult.NoSpeech, AsrResult.Unavailable, is AsrResult.Error -> null
            }
        } else {
            null
        }
        val asrMs = (System.nanoTime() - asrStartNs) / 1_000_000L
        lastAsrMs = asrMs

        val finalPrompt = explicitPrompt?.takeIf { it.isNotBlank() }
            ?: spokenPrompt?.takeIf { it.isNotBlank() }
            ?: AppConfig.DEFAULT_SCENE_QUERY_PROMPT

        lastResolvedPrompt = finalPrompt
        var ttftLogged = false

        return lmManager.streamQuery(imageBytes = frameBytes, prompt = finalPrompt)
            .onStart {
                logger("SceneQuery start: asrMs=$asrMs imagePrepMs=$imagePrepMs frameBytes=${frameBytes?.size ?: 0}")
            }
            .onCompletion {
                val totalMs = (System.nanoTime() - queryStartNs) / 1_000_000L
                logger("SceneQuery done: asrMs=$asrMs imagePrepMs=$imagePrepMs ttftLogged=$ttftLogged totalMs=$totalMs")
            }
    }

    fun cancel() {
        asrEngine?.cancel()
        lmManager.cancelActiveGeneration()
    }
}
