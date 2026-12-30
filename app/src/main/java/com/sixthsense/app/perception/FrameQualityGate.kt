package com.sixthsense.app.perception

import kotlin.math.sqrt

enum class FrameQuality {
    GOOD,
    TOO_DARK,
    BLOCKED
}

data class FrameQualityResult(
    val quality: FrameQuality,
    val rawQuality: FrameQuality,
    val meanY: Float,
    val stdY: Float,
    val spreadY: Int
)

/**
 * Zero-allocation camera occlusion, lens-cover, and low-light detector on a downsampled Y-plane grid.
 *
 * Prevents monocular depth models (e.g., MiDaS) from hallucinating fake obstacles/clear-path depth
 * when the camera lens is covered by a hand, pressed inside a pocket, or pointed into darkness.
 */
class FrameQualityGate(
    private val gridWidth: Int = 32,
    private val gridHeight: Int = 24,
    private val instantDarkMeanThreshold: Float = 12f,
    private val blockedDarkMeanThreshold: Float = 24f,
    private val flatStdThreshold: Float = 10f,
    private val flatSpreadThreshold: Int = 28,
    private val tooDarkMeanThreshold: Float = 32f,
    private val tooDarkStdThreshold: Float = 14f,
    private val confirmBlockedFrames: Int = 2,
    private val confirmFlatBlockedFrames: Int = 3,
    private val confirmClearFrames: Int = 2
) {
    private val sampleCount = gridWidth * gridHeight
    private val samples = IntArray(sampleCount)

    private var currentQuality: FrameQuality = FrameQuality.GOOD
    private var badStreak: Int = 0
    private var goodStreak: Int = 0

    fun evaluate(
        yPlane: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int = width
    ): FrameQualityResult {
        if (width <= 0 || height <= 0 || yPlane.isEmpty()) {
            return FrameQualityResult(
                quality = FrameQuality.BLOCKED,
                rawQuality = FrameQuality.BLOCKED,
                meanY = 0f,
                stdY = 0f,
                spreadY = 0
            )
        }

        val maxIdx = yPlane.size - 1
        var sum = 0L
        var sumSq = 0L
        var outIdx = 0
        for (gy in 0 until gridHeight) {
            val srcY = (gy * height) / gridHeight
            val rowOffset = srcY * rowStride
            for (gx in 0 until gridWidth) {
                val srcX = (gx * width) / gridWidth
                val idx = (rowOffset + srcX).coerceIn(0, maxIdx)
                val v = yPlane[idx].toInt() and 0xFF
                samples[outIdx++] = v
                sum += v
                sumSq += v.toLong() * v.toLong()
            }
        }

        val mean = sum.toDouble() / sampleCount.toDouble()
        val variance = (sumSq.toDouble() / sampleCount.toDouble() - mean * mean).coerceAtLeast(0.0)
        val std = sqrt(variance).toFloat()
        val meanF = mean.toFloat()

        samples.sort()
        val p05 = samples[(sampleCount * 5) / 100]
        val p95 = samples[((sampleCount * 95) / 100).coerceAtMost(sampleCount - 1)]
        val spread = (p95 - p05).coerceAtLeast(0)

        val rawQuality = when {
            meanF < blockedDarkMeanThreshold -> FrameQuality.BLOCKED
            std < flatStdThreshold && spread < flatSpreadThreshold -> FrameQuality.BLOCKED
            meanF < tooDarkMeanThreshold && std < tooDarkStdThreshold -> FrameQuality.TOO_DARK
            else -> FrameQuality.GOOD
        }

        if (rawQuality == FrameQuality.GOOD) {
            badStreak = 0
            goodStreak++
            if (currentQuality != FrameQuality.GOOD && goodStreak >= confirmClearFrames) {
                currentQuality = FrameQuality.GOOD
            }
        } else {
            goodStreak = 0
            badStreak++
            val instantTrigger = rawQuality == FrameQuality.BLOCKED && meanF < instantDarkMeanThreshold
            val requiredFrames = if (rawQuality == FrameQuality.BLOCKED && meanF >= blockedDarkMeanThreshold) {
                confirmFlatBlockedFrames
            } else {
                confirmBlockedFrames
            }
            if (instantTrigger || badStreak >= requiredFrames) {
                currentQuality = rawQuality
            }
        }

        return FrameQualityResult(
            quality = currentQuality,
            rawQuality = rawQuality,
            meanY = meanF,
            stdY = std,
            spreadY = spread
        )
    }

    fun reset() {
        currentQuality = FrameQuality.GOOD
        badStreak = 0
        goodStreak = 0
        samples.fill(0)
    }
}
