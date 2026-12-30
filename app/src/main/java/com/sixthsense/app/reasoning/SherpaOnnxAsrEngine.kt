package com.sixthsense.app.reasoning

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Adapter around sherpa-onnx offline recognizer so the audio capture loop and
 * resource release lifecycle remain decoupled from the optional arm64-v8a AAR.
 */
interface SherpaRecognizerAdapter {
    fun decode(pcm16kHzMono: FloatArray): String?
    fun release()
}

/**
 * Reflection-safe loader for the optional sherpa-onnx Android AAR placed in app/libs/.
 * Returns null cleanly when the AAR or filesDir/models/asr/ weights are not yet provisioned.
 */
object SherpaOnnxLoader {
    private const val OFFLINE_RECOGNIZER_CLASS = "com.k2fsa.sherpa.onnx.OfflineRecognizer"

    fun isAarPresent(): Boolean = try {
        Class.forName(OFFLINE_RECOGNIZER_CLASS)
        true
    } catch (_: Throwable) {
        false
    }

    fun hasAsrModels(modelDir: File): Boolean {
        if (!modelDir.exists() || !modelDir.isDirectory) return false
        val files = modelDir.listFiles() ?: return false
        return files.any { it.isFile && (it.name.endsWith(".onnx") || it.name.endsWith(".bin")) }
    }
}

/**
 * Offline 16 kHz mono PCM ASR engine backed by sherpa-onnx models stored in filesDir/models/asr/
 * with automatic energy-based end-of-speech VAD gating.
 * Guarantees AudioRecord release inside a finally block on every exit path.
 */
class SherpaOnnxAsrEngine(
    private val modelDir: File,
    private val recognizer: SherpaRecognizerAdapter? = null,
    private val sampleRateHz: Int = AppConfig.ASR_SAMPLE_RATE_HZ,
    private val vad: EnergyVad = EnergyVad(sampleRateHz = sampleRateHz)
) : OfflineAsrEngine {

    private val cancelled = AtomicBoolean(false)

    override val isAvailable: Boolean
        get() = recognizer != null && modelDir.exists() && SherpaOnnxLoader.hasAsrModels(modelDir)

    override suspend fun transcribeOnce(maxDurationMs: Long): String? =
        when (val result = captureAndTranscribe(maxDurationMs)) {
            is AsrResult.Success -> result.text
            else -> null
        }

    @SuppressLint("MissingPermission")
    override suspend fun captureAndTranscribe(maxDurationMs: Long): AsrResult = withContext(Dispatchers.IO) {
        val activeRecognizer = recognizer ?: return@withContext AsrResult.Unavailable
        if (!modelDir.exists() || !SherpaOnnxLoader.hasAsrModels(modelDir)) {
            return@withContext AsrResult.Unavailable
        }

        cancelled.set(false)
        vad.reset()

        val minBufBytes = AudioRecord.getMinBufferSize(
            sampleRateHz,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBufBytes <= 0) {
            return@withContext AsrResult.Error("AudioRecord buffer initialization failed")
        }

        val maxSamples = ((sampleRateHz * maxDurationMs) / 1000L).toInt().coerceAtLeast(sampleRateHz)
        val collected = FloatArray(maxSamples)
        val readChunk = ShortArray((minBufBytes / 2).coerceAtLeast(1024))

        var audioRecord: AudioRecord? = null
        var samplesRead = 0
        var stopReason = VadDecision.STOP_MAX_DURATION

        try {
            audioRecord = AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                sampleRateHz,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBufBytes, readChunk.size * 2)
            )
            if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
                return@withContext AsrResult.Error("AudioRecord failed to initialize")
            }

            audioRecord.startRecording()
            while (!cancelled.get() && samplesRead < maxSamples) {
                val toRead = minOf(readChunk.size, maxSamples - samplesRead)
                val n = audioRecord.read(readChunk, 0, toRead)
                if (n <= 0) break

                for (i in 0 until n) {
                    collected[samplesRead + i] = readChunk[i] / 32768f
                }
                samplesRead += n

                val decision = vad.processChunk(readChunk, n)
                if (decision != VadDecision.CONTINUE) {
                    stopReason = decision
                    break
                }
            }
        } catch (t: Throwable) {
            return@withContext AsrResult.Error(t.message ?: "Offline ASR recording error")
        } finally {
            try {
                if (audioRecord?.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    audioRecord.stop()
                }
            } catch (_: IllegalStateException) {
                // Ignore if recording never started
            } finally {
                audioRecord?.release()
            }
        }

        if (cancelled.get() || samplesRead == 0 || stopReason == VadDecision.STOP_NO_SPEECH || !vad.speechDetected) {
            return@withContext AsrResult.NoSpeech(stopReason)
        }

        val trimmed = if (samplesRead == collected.size) collected else collected.copyOf(samplesRead)
        val decoded = try {
            activeRecognizer.decode(trimmed)?.trim()
        } catch (t: Throwable) {
            return@withContext AsrResult.Error(t.message ?: "Offline ASR decode failed")
        }

        return@withContext if (decoded.isNullOrEmpty()) {
            AsrResult.NoSpeech(stopReason)
        } else {
            AsrResult.Success(text = decoded, stopReason = stopReason)
        }
    }

    override fun cancel() {
        cancelled.set(true)
    }

    override fun release() {
        cancelled.set(true)
        recognizer?.release()
    }
}

class FakeOfflineAsrEngine(
    var nextTranscript: String? = null,
    override val isAvailable: Boolean = true,
    var nextResult: AsrResult? = null
) : OfflineAsrEngine {
    override suspend fun transcribeOnce(maxDurationMs: Long): String? = nextTranscript

    override suspend fun captureAndTranscribe(maxDurationMs: Long): AsrResult {
        nextResult?.let { return it }
        if (!isAvailable) return AsrResult.Unavailable
        val text = nextTranscript
        return if (text.isNullOrBlank()) {
            AsrResult.NoSpeech(VadDecision.STOP_NO_SPEECH)
        } else {
            AsrResult.Success(text, VadDecision.STOP_SILENCE)
        }
    }

    override fun cancel() = Unit
    override fun release() = Unit
}
