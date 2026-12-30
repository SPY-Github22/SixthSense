package com.sixthsense.app.reasoning

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.callbackFlow
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

enum class VlmState {
    UNLOADED,
    MODEL_MISSING,
    LOADING,
    READY,
    GENERATING,
    ERROR
}

interface LmStreamCallback {
    fun onToken(token: String)
    fun onComplete()
    fun onError(error: Throwable)
}

interface LmConversationAdapter {
    fun sendImageAndPromptAsync(imageBytes: ByteArray?, prompt: String, callback: LmStreamCallback)
    fun cancelProcess()
    fun close()
}

interface LmEngineAdapter {
    fun initialize()
    fun createConversation(): LmConversationAdapter
    fun close()
}

interface LmEngineFactory {
    fun create(modelPath: String): LmEngineAdapter
}

interface InactivityScheduler {
    fun schedule(delayMs: Long, task: Runnable): () -> Unit
    fun shutdown()
}

class DefaultInactivityScheduler : InactivityScheduler {
    private val scheduler: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "LiteRtLmIdleTimer").apply { isDaemon = true }
    }

    override fun schedule(delayMs: Long, task: Runnable): () -> Unit {
        val future: ScheduledFuture<*> = scheduler.schedule(task, delayMs, TimeUnit.MILLISECONDS)
        return { future.cancel(false) }
    }

    override fun shutdown() {
        scheduler.shutdownNow()
    }
}

class RealLiteRtLmEngineFactory(
    private val cacheDir: String? = null,
    private val preferredBackend: Backend = Backend.GPU()
) : LmEngineFactory {
    override fun create(modelPath: String): LmEngineAdapter {
        val visionBackend = when (preferredBackend) {
            is Backend.GPU -> Backend.GPU()
            else -> Backend.CPU()
        }
        val config = EngineConfig(
            modelPath = modelPath,
            backend = preferredBackend,
            visionBackend = visionBackend,
            maxNumTokens = 96,
            maxNumImages = 1,
            cacheDir = cacheDir
        )
        val engine = Engine(config)
        return object : LmEngineAdapter {
            override fun initialize() {
                engine.initialize()
            }

            override fun createConversation(): LmConversationAdapter {
                val conv: Conversation = engine.createConversation(ConversationConfig())
                return object : LmConversationAdapter {
                    override fun sendImageAndPromptAsync(
                        imageBytes: ByteArray?,
                        prompt: String,
                        callback: LmStreamCallback
                    ) {
                        val contentList = buildList {
                            if (imageBytes != null && imageBytes.isNotEmpty()) {
                                add(Content.ImageBytes(imageBytes))
                            }
                            add(Content.Text(prompt))
                        }
                        val contents = Contents.of(contentList)
                        conv.sendMessageAsync(
                            contents,
                            object : MessageCallback {
                                override fun onMessage(message: Message) {
                                    val text = message.contents.contents
                                        .filterIsInstance<Content.Text>()
                                        .joinToString("") { it.text }
                                    if (text.isNotEmpty()) {
                                        callback.onToken(text)
                                    }
                                }

                                override fun onDone() {
                                    callback.onComplete()
                                }

                                override fun onError(throwable: Throwable) {
                                    callback.onError(throwable)
                                }
                            }
                        )
                    }

                    override fun cancelProcess() {
                        conv.cancelProcess()
                    }

                    override fun close() {
                        conv.close()
                    }
                }
            }

            override fun close() {
                engine.close()
            }
        }
    }
}

/**
 * Owns LiteRT-LM Engine and Conversation exclusively on a single-thread executor ("LiteRtLmThread").
 * Enforces strict lifecycle rules:
 * - Never calls close() on an Engine whose initialize() threw.
 * - Always cancels and awaits active streaming termination BEFORE closing Conversation then Engine.
 * - Lazy-loads weights from device filesystem (filesDir/models/) and auto-unloads after 60s idle.
 */
class LiteRtLmManager(
    private val modelFile: File,
    private val engineFactory: LmEngineFactory = RealLiteRtLmEngineFactory(),
    private val fallbackEngineFactory: LmEngineFactory? = null,
    private val inactivityTimeoutMs: Long = AppConfig.VLM_INACTIVITY_TIMEOUT_MS,
    private val inactivityScheduler: InactivityScheduler = DefaultInactivityScheduler(),
    private val streamTerminateTimeoutMs: Long = 5_000L,
    private val logger: (String) -> Unit = {}
) {
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, THREAD_NAME).apply { isDaemon = true }
    }

    private val _state = MutableStateFlow(VlmState.UNLOADED)
    val state: StateFlow<VlmState> = _state.asStateFlow()

    private val _lastError = MutableStateFlow<String?>(null)
    val lastError: StateFlow<String?> = _lastError.asStateFlow()

    // Owned EXCLUSIVELY by LiteRtLmThread
    private var engine: LmEngineAdapter? = null
    private var conversation: LmConversationAdapter? = null

    private val activeStreamLatch = AtomicReference<CountDownLatch?>(null)
    private val isShutDown = AtomicBoolean(false)
    private var cancelIdleTask: (() -> Unit)? = null

    fun warmUp() {
        if (isShutDown.get()) return
        executor.execute {
            ensureLoadedOnLmThread()
            if (_state.value == VlmState.READY) {
                scheduleInactivityUnload()
            }
        }
    }

    fun streamQuery(imageBytes: ByteArray?, prompt: String): Flow<String> = callbackFlow {
        if (isShutDown.get()) {
            close(IllegalStateException("LiteRtLmManager is shut down"))
            return@callbackFlow
        }

        val cancelled = AtomicBoolean(false)
        executor.execute {
            cancelScheduledIdleUnload()
            if (!ensureLoadedOnLmThread()) {
                val msg = _lastError.value ?: "Model unavailable (state=${_state.value})"
                close(IllegalStateException(msg))
                return@execute
            }

            // Wait for any previous generation to terminate cleanly before starting a new one
            cancelAndAwaitActiveStreamOnLmThread()

            val conv = conversation
            if (conv == null || cancelled.get() || isShutDown.get()) {
                if (_state.value == VlmState.GENERATING) _state.value = VlmState.READY
                close()
                return@execute
            }

            val latch = CountDownLatch(1)
            activeStreamLatch.set(latch)
            _state.value = VlmState.GENERATING

            try {
                conv.sendImageAndPromptAsync(
                    imageBytes = imageBytes,
                    prompt = prompt,
                    callback = object : LmStreamCallback {
                        override fun onToken(token: String) {
                            if (!cancelled.get()) {
                                trySend(token)
                            }
                        }

                        override fun onComplete() {
                            finishStream(latch, null)
                        }

                        override fun onError(error: Throwable) {
                            finishStream(latch, error)
                        }

                        private fun finishStream(doneLatch: CountDownLatch, error: Throwable?) {
                            activeStreamLatch.compareAndSet(doneLatch, null)
                            doneLatch.countDown()
                            if (error is java.util.concurrent.CancellationException && !isShutDown.get()) {
                                // litertlm-android 0.21.x poisons a Conversation after cancelProcess(); recreate cleanly.
                                executor.execute {
                                    recreateConversationOnLmThread()
                                }
                            }
                            if (!isShutDown.get() && _state.value == VlmState.GENERATING) {
                                _state.value = VlmState.READY
                                scheduleInactivityUnload()
                            }
                            if (error != null && !cancelled.get()) {
                                _lastError.value = error.message
                                close(error)
                            } else {
                                close()
                            }
                        }
                    }
                )
            } catch (t: Throwable) {
                activeStreamLatch.compareAndSet(latch, null)
                latch.countDown()
                _lastError.value = t.message
                _state.value = VlmState.ERROR
                close(t)
            }
        }

        awaitClose {
            cancelled.set(true)
            if (!isShutDown.get()) {
                cancelActiveGeneration()
            }
        }
    }

    fun cancelActiveGeneration() {
        if (isShutDown.get()) return
        executor.execute {
            cancelAndAwaitActiveStreamOnLmThread()
            if (_state.value == VlmState.GENERATING) {
                _state.value = VlmState.READY
                scheduleInactivityUnload()
            }
        }
    }

    fun unload() {
        if (isShutDown.get()) return
        executor.execute {
            cancelScheduledIdleUnload()
            closeResourcesOnLmThread()
            _state.value = VlmState.UNLOADED
        }
    }

    /**
     * Safe asynchronous shutdown off any ViewModel scope.
     * Cancels active generation, awaits termination, then closes Conversation then Engine
     * exclusively on LiteRtLmThread.
     */
    fun shutdown(awaitCompletion: Boolean = false) {
        if (!isShutDown.compareAndSet(false, true)) return
        cancelScheduledIdleUnload()
        val future = executor.submit {
            closeResourcesOnLmThread()
            _state.value = VlmState.UNLOADED
        }
        inactivityScheduler.shutdown()
        executor.shutdown()
        if (awaitCompletion) {
            try {
                future.get(streamTerminateTimeoutMs + 2_000L, TimeUnit.MILLISECONDS)
            } catch (t: Throwable) {
                logger("LiteRtLmManager shutdown wait warning: ${t.message}")
            }
        }
    }

    private fun ensureLoadedOnLmThread(): Boolean {
        if (engine != null && conversation != null) return true

        if (!modelFile.exists()) {
            _lastError.value = "Model missing at ${modelFile.absolutePath}"
            _state.value = VlmState.MODEL_MISSING
            return false
        }

        _state.value = VlmState.LOADING
        _lastError.value = null

        // Try primary engine factory; if initialize() fails and fallback factory is provided, retry once on CPU.
        // CRITICAL: Never call close() on an engine whose initialize() threw.
        val initialized = tryInitEngine(engineFactory, modelFile.absolutePath)
            ?: if (fallbackEngineFactory != null) {
                logger("Primary LiteRT-LM backend failed; retrying with fallback backend")
                tryInitEngine(fallbackEngineFactory, modelFile.absolutePath)
            } else {
                null
            }

        if (initialized == null) {
            _state.value = VlmState.ERROR
            return false
        }

        // Only store reference AFTER initialize() succeeded cleanly.
        engine = initialized
        return try {
            conversation = initialized.createConversation()
            _state.value = VlmState.READY
            true
        } catch (t: Throwable) {
            logger("LiteRT-LM createConversation() failed: ${t.message}")
            _lastError.value = t.message ?: "Conversation creation failed"
            closeResourcesOnLmThread()
            _state.value = VlmState.ERROR
            false
        }
    }

    private fun tryInitEngine(factory: LmEngineFactory, modelPath: String): LmEngineAdapter? {
        val candidate = try {
            factory.create(modelPath)
        } catch (t: Throwable) {
            logger("LiteRT-LM create() failed: ${t.message}")
            _lastError.value = t.message ?: "Failed to create LiteRT-LM engine"
            return null
        }

        return try {
            candidate.initialize()
            candidate
        } catch (t: Throwable) {
            // CRITICAL: Never call close() on an engine whose initialize() threw.
            logger("LiteRT-LM initialize() failed; NOT calling close(): ${t.message}")
            _lastError.value = t.message ?: "Engine initialization failed"
            null
        }
    }

    private fun cancelAndAwaitActiveStreamOnLmThread() {
        val latch = activeStreamLatch.get() ?: return
        try {
            conversation?.cancelProcess()
        } catch (t: Throwable) {
            logger("cancelProcess() error: ${t.message}")
        }
        try {
            latch.await(streamTerminateTimeoutMs, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } finally {
            activeStreamLatch.compareAndSet(latch, null)
        }
        if (!isShutDown.get() && engine != null) {
            recreateConversationOnLmThread()
        }
    }

    private fun recreateConversationOnLmThread() {
        val eng = engine ?: return
        val oldConv = conversation
        conversation = null
        if (oldConv != null) {
            try {
                oldConv.close()
            } catch (t: Throwable) {
                logger("conversation.close() during recreate error: ${t.message}")
            }
        }
        try {
            conversation = eng.createConversation()
            logger("Recreated clean LiteRT-LM Conversation after cancel")
        } catch (t: Throwable) {
            logger("Failed to recreate Conversation: ${t.message}")
            _lastError.value = t.message
            _state.value = VlmState.ERROR
        }
    }

    private fun closeResourcesOnLmThread() {
        // Always cancel and wait for streaming termination before closing Conversation then Engine.
        cancelAndAwaitActiveStreamOnLmThread()

        val conv = conversation
        conversation = null
        if (conv != null) {
            try {
                conv.close()
            } catch (t: Throwable) {
                logger("conversation.close() error: ${t.message}")
            }
        }

        val eng = engine
        engine = null
        if (eng != null) {
            try {
                eng.close()
            } catch (t: Throwable) {
                logger("engine.close() error: ${t.message}")
            }
        }
    }

    private fun scheduleInactivityUnload() {
        cancelScheduledIdleUnload()
        if (isShutDown.get()) return
        cancelIdleTask = inactivityScheduler.schedule(inactivityTimeoutMs) {
            if (!isShutDown.get()) {
                executor.execute {
                    if (activeStreamLatch.get() == null && _state.value == VlmState.READY) {
                        logger("Inactivity timeout (${inactivityTimeoutMs}ms) reached; unloading VLM")
                        closeResourcesOnLmThread()
                        _state.value = VlmState.UNLOADED
                    }
                }
            }
        }
    }

    private fun cancelScheduledIdleUnload() {
        cancelIdleTask?.invoke()
        cancelIdleTask = null
    }

    companion object {
        const val THREAD_NAME = "LiteRtLmThread"
    }
}
