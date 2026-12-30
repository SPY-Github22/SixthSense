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
 * Offline 16 kHz mono PCM ASR engine backed by sherpa-onnx models stored in filesDir/models/.
 * Guarantees AudioRecord release inside a finally block on every exit path.
 */
class SherpaOnnxAsrEngine(
    private val modelDir: File,
    private val recognizer: SherpaRecognizerAdapter? = null,
    private val sampleRateHz: Int = AppConfig.ASR_SAMPLE_RATE_HZ
) : OfflineAsrEngine {

    private val cancelled = AtomicBoolean(false)

    override val isAvailable: Boolean
        get() = recognizer != null && modelDir.exists()

    @SuppressLint("MissingPermission")
    override suspend fun transcribeOnce(maxDurationMs: Long): String? = withContext(Dispatchers.IO) {
        val activeRecognizer = recognizer ?: return@withContext null
        if (!modelDir.exists()) return@withContext null

        cancelled.set(false)
        val minBufBytes = AudioRecord.getMinBufferSize(
            sampleRateHz,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBufBytes <= 0) return@withContext null

        val maxSamples = ((sampleRateHz * maxDurationMs) / 1000L).toInt().coerceAtLeast(sampleRateHz)
        val collected = FloatArray(maxSamples)
        val readChunk = ShortArray((minBufBytes / 2).coerceAtLeast(1024))

        var audioRecord: AudioRecord? = null
        var samplesRead = 0
        try {
            audioRecord = AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                sampleRateHz,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBufBytes, readChunk.size * 2)
            )
            if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
                return@withContext null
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
            }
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

        if (samplesRead == 0 || cancelled.get()) return@withContext null
        val trimmed = if (samplesRead == collected.size) collected else collected.copyOf(samplesRead)
        activeRecognizer.decode(trimmed)?.trim()?.takeIf { it.isNotEmpty() }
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
    var nextTranscript: String? = null
) : OfflineAsrEngine {
    override val isAvailable: Boolean = true
    override suspend fun transcribeOnce(maxDurationMs: Long): String? = nextTranscript
    override fun cancel() = Unit
    override fun release() = Unit
}
