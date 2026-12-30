package com.sixthsense.app.reasoning

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class LiteRtLmManagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun missingModelTransitionsToModelMissingAndNeverCloses() {
        val factoryCalled = AtomicInteger(0)
        val missing = File(tempFolder.root, "missing.litertlm")
        val manager = LiteRtLmManager(
            modelFile = missing,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter {
                    factoryCalled.incrementAndGet()
                    error("Should not be called")
                }
            }
        )

        manager.warmUp()
        Thread.sleep(150)

        assertEquals(VlmState.MODEL_MISSING, manager.state.value)
        assertEquals(0, factoryCalled.get())
        manager.shutdown(awaitCompletion = true)
    }

    @Test
    fun failedInitializeTransitionsToErrorAndNeverCallsClose() {
        val modelFile = tempFolder.newFile("gemma-4-E2B-it.litertlm")
        val closeCount = AtomicInteger(0)

        val manager = LiteRtLmManager(
            modelFile = modelFile,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter = object : LmEngineAdapter {
                    override fun initialize() {
                        throw RuntimeException("Simulated corrupt weights / OOM")
                    }

                    override fun createConversation(): LmConversationAdapter {
                        error("Must not create conversation after failed init")
                    }

                    override fun close() {
                        closeCount.incrementAndGet()
                    }
                }
            }
        )

        manager.warmUp()
        Thread.sleep(150)

        assertEquals(VlmState.ERROR, manager.state.value)
        assertEquals("close() MUST NOT be called when initialize() throws", 0, closeCount.get())
        manager.shutdown(awaitCompletion = true)
        assertEquals("shutdown() must still not call close() on failed engine", 0, closeCount.get())
    }

    @Test
    fun cancelBeforeCloseOrderingAndSingleThreadOwnership() {
        val modelFile = tempFolder.newFile("gemma-4-E2B-it.litertlm")
        val events = Collections.synchronizedList(mutableListOf<String>())
        val threadNames = Collections.synchronizedList(mutableListOf<String>())
        val streamStarted = CountDownLatch(1)
        val streamWorker = Executors.newSingleThreadExecutor()

        val manager = LiteRtLmManager(
            modelFile = modelFile,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter = object : LmEngineAdapter {
                    override fun initialize() {
                        threadNames += Thread.currentThread().name
                        events += "engine.init"
                    }

                    override fun createConversation(): LmConversationAdapter {
                        threadNames += Thread.currentThread().name
                        events += "conv.create"
                        return object : LmConversationAdapter {
                            private var activeCallback: LmStreamCallback? = null

                            override fun sendImageAndPromptAsync(
                                imageBytes: ByteArray?,
                                prompt: String,
                                callback: LmStreamCallback
                            ) {
                                threadNames += Thread.currentThread().name
                                activeCallback = callback
                                streamStarted.countDown()
                                streamWorker.execute {
                                    callback.onToken("Bus ")
                                }
                            }

                            override fun cancelProcess() {
                                threadNames += Thread.currentThread().name
                                events += "conv.cancelProcess"
                                // Complete callback asynchronously as native runtime would
                                streamWorker.execute {
                                    Thread.sleep(40)
                                    events += "stream.terminated"
                                    activeCallback?.onComplete()
                                }
                            }

                            override fun close() {
                                threadNames += Thread.currentThread().name
                                events += "conv.close"
                            }
                        }
                    }

                    override fun close() {
                        threadNames += Thread.currentThread().name
                        events += "engine.close"
                    }
                }
            }
        )

        val tokens = Collections.synchronizedList(mutableListOf<String>())
        runBlocking {
            val job = launch(Dispatchers.Default) {
                manager.streamQuery(null, "What is ahead?").take(5).toList(tokens)
            }
            assertTrue("Stream should start", streamStarted.await(2, TimeUnit.SECONDS))
            manager.shutdown(awaitCompletion = true)
            job.join()
        }
        streamWorker.shutdownNow()

        val cancelIdx = events.indexOf("conv.cancelProcess")
        val termIdx = events.indexOf("stream.terminated")
        val convCloseIdx = events.indexOf("conv.close")
        val engineCloseIdx = events.indexOf("engine.close")

        assertTrue("Expected cancelProcess before stream.terminated: $events", cancelIdx in 0 until termIdx)
        assertTrue("Expected stream.terminated before conv.close: $events", termIdx in 0 until convCloseIdx)
        assertTrue("Expected conv.close before engine.close: $events", convCloseIdx in 0 until engineCloseIdx)
        assertTrue(
            "All engine/conversation calls must run on ${LiteRtLmManager.THREAD_NAME}, got $threadNames",
            threadNames.all { it == LiteRtLmManager.THREAD_NAME }
        )
    }

    @Test
    fun inactivityAutoUnloadsToUnloadedState() {
        val modelFile = tempFolder.newFile("gemma-4-E2B-it.litertlm")
        var scheduledDelayMs = -1L
        var scheduledTask: Runnable? = null
        val engineClosed = AtomicInteger(0)

        val fakeScheduler = object : InactivityScheduler {
            override fun schedule(delayMs: Long, task: Runnable): () -> Unit {
                scheduledDelayMs = delayMs
                scheduledTask = task
                return { scheduledTask = null }
            }

            override fun shutdown() = Unit
        }

        val manager = LiteRtLmManager(
            modelFile = modelFile,
            engineFactory = object : LmEngineFactory {
                override fun create(modelPath: String): LmEngineAdapter = object : LmEngineAdapter {
                    override fun initialize() = Unit
                    override fun createConversation(): LmConversationAdapter = object : LmConversationAdapter {
                        override fun sendImageAndPromptAsync(
                            imageBytes: ByteArray?,
                            prompt: String,
                            callback: LmStreamCallback
                        ) = Unit
                        override fun cancelProcess() = Unit
                        override fun close() = Unit
                    }

                    override fun close() {
                        engineClosed.incrementAndGet()
                    }
                }
            },
            inactivityTimeoutMs = 60_000L,
            inactivityScheduler = fakeScheduler
        )

        manager.warmUp()
        Thread.sleep(150)
        assertEquals(VlmState.READY, manager.state.value)
        assertEquals(60_000L, scheduledDelayMs)

        // Advance virtual time past 60s idle
        scheduledTask?.run()
        Thread.sleep(150)

        assertEquals(VlmState.UNLOADED, manager.state.value)
        assertEquals(1, engineClosed.get())
        manager.shutdown(awaitCompletion = true)
    }
}
