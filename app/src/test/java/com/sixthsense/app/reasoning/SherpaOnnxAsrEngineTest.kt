package com.sixthsense.app.reasoning

import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class SherpaOnnxAsrEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun missingAsrModelDirReturnsUnavailableWithoutThrowing() = runBlocking {
        val missingDir = File(tempFolder.root, "models/asr")
        val fakeRecognizer = object : SherpaRecognizerAdapter {
            override fun decode(pcm16kHzMono: FloatArray): String = "unused"
            override fun release() = Unit
        }
        val engine = SherpaOnnxAsrEngine(modelDir = missingDir, recognizer = fakeRecognizer)

        assertFalse(engine.isAvailable)
        assertEquals(AsrResult.Unavailable, engine.captureAndTranscribe())
    }

    @Test
    fun sceneQueryUseCaseFallsBackToDefaultPromptOnUnavailableOrNoSpeech() = runBlocking {
        val vlmFile = tempFolder.newFile("gemma-4-E2B-it.litertlm")
        val capturedPrompts = mutableListOf<String>()
        val worker = Executors.newSingleThreadExecutor()

        val lmManager = LiteRtLmManager(
            modelFile = vlmFile,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter = object : LmEngineAdapter {
                    override fun initialize() = Unit
                    override fun createConversation(): LmConversationAdapter = object : LmConversationAdapter {
                        override fun sendImageAndPromptAsync(
                            imageBytes: ByteArray?,
                            prompt: String,
                            callback: LmStreamCallback
                        ) {
                            capturedPrompts += prompt
                            worker.execute {
                                callback.onToken("Clear path.")
                                callback.onComplete()
                            }
                        }
                        override fun cancelProcess() = Unit
                        override fun close() = Unit
                    }
                    override fun close() = Unit
                }
            }
        )

        // Case 1: AsrResult.Unavailable
        val useCaseUnavailable = SceneQueryUseCase(
            lmManager = lmManager,
            latestFrameJpegProvider = { null },
            asrEngine = FakeOfflineAsrEngine(isAvailable = false)
        )
        useCaseUnavailable.query(captureVoiceQuery = true).toList()
        assertEquals(AppConfig.DEFAULT_SCENE_QUERY_PROMPT, useCaseUnavailable.lastResolvedPrompt)

        // Case 2: AsrResult.NoSpeech (STOP_NO_SPEECH)
        val useCaseNoSpeech = SceneQueryUseCase(
            lmManager = lmManager,
            latestFrameJpegProvider = { null },
            asrEngine = FakeOfflineAsrEngine(nextResult = AsrResult.NoSpeech(VadDecision.STOP_NO_SPEECH))
        )
        useCaseNoSpeech.query(captureVoiceQuery = true).toList()
        assertEquals(AppConfig.DEFAULT_SCENE_QUERY_PROMPT, useCaseNoSpeech.lastResolvedPrompt)

        val latch = CountDownLatch(1)
        lmManager.shutdown(awaitCompletion = true)
        latch.countDown()
        latch.await(1, TimeUnit.SECONDS)
        worker.shutdownNow()

        assertEquals(2, capturedPrompts.size)
        assertEquals(AppConfig.DEFAULT_SCENE_QUERY_PROMPT, capturedPrompts[0])
        assertEquals(AppConfig.DEFAULT_SCENE_QUERY_PROMPT, capturedPrompts[1])
    }
}
