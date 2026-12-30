package com.sixthsense.app.audio

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import com.sixthsense.app.sensors.AudioRoute
import kotlinx.coroutines.flow.Flow
import java.util.Locale
import java.util.UUID

/**
 * Offline-only Android TextToSpeech wrapper supporting:
 * - en-IN / hi-IN / ml-IN offline voice preference
 * - Sentence-chunked streaming playback for low time-to-first-audio
 * - Private AudioAttributes routing driven by ProximityAudioRouter
 */
class OfflineTtsEngine(
    context: Context,
    private val chunker: SentenceChunker = SentenceChunker()
) {
    private var tts: TextToSpeech? = null
    private var isInitialized = false
    private var activeRoute: AudioRoute = AudioRoute.HELD_PRIVATE

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                configureOfflineLocale()
                isInitialized = true
            }
        }
    }

    private fun configureOfflineLocale() {
        val engine = tts ?: return
        val preferredLocales = listOf(
            Locale("en", "IN"),
            Locale("hi", "IN"),
            Locale("ml", "IN"),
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
                return
            }
        }
        engine.language = preferredLocales.first()
    }

    fun applyRoute(route: AudioRoute) {
        activeRoute = route
        val engine = tts ?: return
        val attributes = when (route) {
            AudioRoute.EARPIECE -> AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            AudioRoute.BLUETOOTH_OPEN_EAR -> AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            AudioRoute.HELD_PRIVATE -> return
        }
        engine.setAudioAttributes(attributes)
        if (route == AudioRoute.HELD_PRIVATE) {
            engine.stop()
        }
    }

    fun speak(text: String, flushQueue: Boolean = false) {
        if (!isInitialized || text.isBlank()) return
        if (activeRoute == AudioRoute.HELD_PRIVATE) return
        val queueMode = if (flushQueue) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(text, queueMode, null, UUID.randomUUID().toString())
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
                if (route != AudioRoute.HELD_PRIVATE) {
                    speak(sentence, flushQueue = false)
                }
                onSentenceSpoken(sentence)
            }
        }
        val tail = chunker.flush()
        if (tail != null) {
            val route = routeProvider()
            applyRoute(route)
            if (route != AudioRoute.HELD_PRIVATE) {
                speak(tail, flushQueue = false)
            }
            onSentenceSpoken(tail)
        }
    }

    fun stop() {
        chunker.reset()
        tts?.stop()
    }

    fun shutdown() {
        chunker.reset()
        tts?.stop()
        tts?.shutdown()
        tts = null
        isInitialized = false
    }
}
