package com.sixthsense.app.reasoning

import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.concurrent.Executors

class SceneQueryFastBypassTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun unavailableAsrBypassesImmediatelyWithZeroWait() {
        runBlocking {
        val vlmFile = tempFolder.newFile("gemma-4-E2B-it.litertlm")
        val worker = Executors.newSingleThreadExecutor()
        val manager = LiteRtLmManager(
            modelFile = vlmFile,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter = object : LmEngineAdapter {
                    override fun initialize() = Unit
                    override fun createConversation(): LmConversationAdapter = object : LmConversationAdapter {
                        override fun sendImageAndPromptAsync(imageBytes: ByteArray?, prompt: String, callback: LmStreamCallback) {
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

        val useCase = SceneQueryUseCase(
            lmManager = manager,
            latestFrameJpegProvider = { null },
            asrEngine = FakeOfflineAsrEngine(isAvailable = false)
        )

        val startNs = System.nanoTime()
        val tokens = useCase.query(captureVoiceQuery = true).toList()
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

        assertEquals(AppConfig.DEFAULT_SCENE_QUERY_PROMPT, useCase.lastResolvedPrompt)
        assertTrue("Expected instant ASR bypass (<= 5ms), got ${useCase.lastAsrMs}ms", useCase.lastAsrMs <= 5L)
        assertTrue("Expected fast dispatch (< 1000ms), got ${elapsedMs}ms", elapsedMs < 1000L)
        assertEquals(listOf("Clear path."), tokens)

        manager.shutdown(awaitCompletion = true)
        worker.shutdownNow()
        }
    }
}
