package com.sixthsense.app.audio

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.util.Log
import com.sixthsense.app.sensors.AudioRoute
import kotlinx.coroutines.flow.Flow
import java.util.Locale
import java.util.UUID

/**
 * Pure-Kotlin speech buffer holding sentences generated while in HELD_PRIVATE mode,
 * replaying them immediately once audio routes to EARPIECE, BLUETOOTH_OPEN_EAR, or Speaker.
 */
class PrivateSpeechBuffer(private val maxSentences: Int = 8) {
    private val queue = ArrayDeque<String>()

    @Synchronized
    fun enqueue(sentence: String) {
        if (sentence.isBlank()) return
        if (queue.size >= maxSentences) {
            queue.removeFirst()
        }
        queue.addLast(sentence)
    }

    @Synchronized
    fun drainAll(): List<String> {
        if (queue.isEmpty()) return emptyList()
        val items = queue.toList()
        queue.clear()
        return items
    }

    @Synchronized
    fun clear() {
        queue.clear()
    }

    @Synchronized
    fun size(): Int = queue.size
}

/**
 * Offline-only Android TextToSpeech wrapper supporting:
 * - en-IN / hi-IN / ml-IN offline voice preference with graceful Locale.getDefault() fallback
 * - Sentence-chunked streaming playback for low time-to-first-audio
 * - Buffered HELD_PRIVATE -> EARPIECE replay queue
 * - Optional Speaker override for desk testing
 */
class OfflineTtsEngine(
    context: Context,
    private val chunker: SentenceChunker = SentenceChunker(),
    private val privateBuffer: PrivateSpeechBuffer = PrivateSpeechBuffer()
) {
    private var tts: TextToSpeech? = null
    private var isInitialized = false
    private var activeRoute: AudioRoute = AudioRoute.HELD_PRIVATE

    @Volatile
    var speakerOutputEnabled: Boolean = false
        set(value) {
            field = value
            if (value) {
                flushPendingIfAudible(activeRoute)
            }
        }

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                configureLocaleWithFallback()
                isInitialized = true
                Log.i(TAG, "TTS initialized successfully")
                flushPendingIfAudible(activeRoute)
            } else {
                Log.e(TAG, "TTS init failed with status=$status")
            }
        }
    }

    private fun configureLocaleWithFallback() {
        val engine = tts ?: return
        val preferredLocales = listOf(
            Locale("en", "IN"),
            Locale("hi", "IN"),
            Locale("ml", "IN"),
            Locale.getDefault(),
            Locale.ENGLISH
        )

        val offlineVoices = try {
            engine.voices?.filter { !it.isNetworkConnectionRequired }.orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }

        for (locale in preferredLocales) {
            val matchingVoice = offlineVoices.firstOrNull {
                it.locale.language == locale.language &&
                    (locale.country.isEmpty() || it.locale.country == locale.country)
            } ?: offlineVoices.firstOrNull { it.locale.language == locale.language }

            if (matchingVoice != null) {
                engine.voice = matchingVoice
                Log.i(TAG, "TTS selected offline voice=${matchingVoice.name} locale=${matchingVoice.locale}")
                return
            }
        }

        val fallbackLocale = Locale.getDefault()
        val langResult = engine.setLanguage(fallbackLocale)
        Log.i(TAG, "TTS falling back to default locale=$fallbackLocale result=$langResult")
    }

    fun applyRoute(route: AudioRoute) {
        activeRoute = route
        val engine = tts ?: return
        val attributes = when {
            speakerOutputEnabled -> AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            route == AudioRoute.EARPIECE -> AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            route == AudioRoute.BLUETOOTH_OPEN_EAR -> AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            else -> {
                engine.stop()
                return
            }
        }
        engine.setAudioAttributes(attributes)
        flushPendingIfAudible(route)
    }

    fun flushPendingIfAudible(route: AudioRoute) {
        if (!isInitialized) return
        if (!speakerOutputEnabled && route == AudioRoute.HELD_PRIVATE) return
        val pending = privateBuffer.drainAll()
        for (sentence in pending) {
            speakInternal(sentence, flushQueue = false)
        }
    }

    fun speak(text: String, flushQueue: Boolean = false) {
        if (text.isBlank()) return
        if (!speakerOutputEnabled && activeRoute == AudioRoute.HELD_PRIVATE) {
            privateBuffer.enqueue(text)
            Log.i(TAG, "TTS buffered privately (raise phone to ear or enable Speaker): $text")
            return
        }
        if (!isInitialized) {
            privateBuffer.enqueue(text)
            Log.w(TAG, "TTS not yet initialized; buffered sentence")
            return
        }
        speakInternal(text, flushQueue)
    }

    private fun speakInternal(text: String, flushQueue: Boolean) {
        val queueMode = if (flushQueue) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val code = tts?.speak(text, queueMode, null, UUID.randomUUID().toString())
        Log.i(TAG, "TTS speak(speaker=$speakerOutputEnabled, route=$activeRoute) code=$code: $text")
    }

    suspend fun speakStream(
        tokens: Flow<String>,
        routeProvider: () -> AudioRoute,
        onSentenceSpoken: (String) -> Unit = {}
    ) {
        chunker.reset()
        tokens.collect { token ->
            val ready = chunker.append(token)
            for (sentence in ready) {
                val route = routeProvider()
                applyRoute(route)
                speak(sentence, flushQueue = false)
                onSentenceSpoken(sentence)
            }
        }
        val tail = chunker.flush()
        if (tail != null) {
            val route = routeProvider()
            applyRoute(route)
            speak(tail, flushQueue = false)
            onSentenceSpoken(tail)
        }
    }

    fun stop() {
        chunker.reset()
        privateBuffer.clear()
        tts?.stop()
    }

    fun shutdown() {
        chunker.reset()
        privateBuffer.clear()
        tts?.stop()
        tts?.shutdown()
        tts = null
        isInitialized = false
    }

    companion object {
        private const val TAG = "SixthSense"
    }
}
