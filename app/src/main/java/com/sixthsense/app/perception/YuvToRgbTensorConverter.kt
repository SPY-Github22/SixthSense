package com.sixthsense.app.perception

import java.nio.ByteBuffer
import java.nio.FloatBuffer

/**
 * Zero-Bitmap YUV_420_888 to RGB tensor preprocessor.
 * Supports caller-reused FloatArray, ByteArray, ByteBuffer (UINT8), and FloatBuffer (FLOAT32 normalized)
 * outputs with zero per-frame heap allocations.
 */
class YuvToRgbTensorConverter(
    val inputSpec: ModelInputSpec
) {
    constructor(
        targetWidth: Int,
        targetHeight: Int,
        isQuantizedUint8: Boolean = false
    ) : this(
        ModelInputSpec(
            width = targetWidth,
            height = targetHeight,
            isQuantizedUint8 = isQuantizedUint8
        )
    )

    val targetWidth: Int = inputSpec.width
    val targetHeight: Int = inputSpec.height
    val expectedBufferSize: Int = inputSpec.elementCount

    /**
     * Converts YUV_420_888 planes directly into a pre-allocated [ByteBuffer] (UINT8 [0..255]).
     */
    fun convertIntoByteBuffer(
        yPlane: ByteArray,
        uPlane: ByteArray,
        vPlane: ByteArray,
        srcWidth: Int,
        srcHeight: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        outBuffer: ByteBuffer
    ) {
        require(outBuffer.capacity() >= expectedBufferSize) {
            "ByteBuffer capacity ${outBuffer.capacity()} < expected $expectedBufferSize"
        }
        outBuffer.clear()
        val yMax = yPlane.size - 1
        val uMax = uPlane.size - 1
        val vMax = vPlane.size - 1

        for (dy in 0 until targetHeight) {
            val sy = (dy * srcHeight) / targetHeight
            val yRowOffset = sy * yRowStride
            val uvRowOffset = (sy shr 1) * uvRowStride

            for (dx in 0 until targetWidth) {
                val sx = (dx * srcWidth) / targetWidth
                val yIdx = (yRowOffset + sx).coerceIn(0, yMax)
                val uvIdx = uvRowOffset + (sx shr 1) * uvPixelStride

                val y = yPlane[yIdx].toInt() and 0xFF
                val u = (uPlane[uvIdx.coerceIn(0, uMax)].toInt() and 0xFF) - 128
                val v = (vPlane[uvIdx.coerceIn(0, vMax)].toInt() and 0xFF) - 128

                val r = (y + ((1436 * v) shr 10)).coerceIn(0, 255)
                val g = (y - ((352 * u + 731 * v) shr 10)).coerceIn(0, 255)
                val b = (y + ((1815 * u) shr 10)).coerceIn(0, 255)

                outBuffer.put(r.toByte())
                outBuffer.put(g.toByte())
                outBuffer.put(b.toByte())
            }
        }
        outBuffer.flip()
    }

    /**
     * Converts YUV_420_888 planes directly into a pre-allocated [FloatBuffer]
     * using [inputSpec.mean] and [inputSpec.std]: `(channel - mean[c]) / std[c]`.
     */
    fun convertIntoFloatBuffer(
        yPlane: ByteArray,
        uPlane: ByteArray,
        vPlane: ByteArray,
        srcWidth: Int,
        srcHeight: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        outBuffer: FloatBuffer
    ) {
        require(outBuffer.capacity() >= expectedBufferSize) {
            "FloatBuffer capacity ${outBuffer.capacity()} < expected $expectedBufferSize"
        }
        outBuffer.clear()
        val meanR = inputSpec.mean[0]
        val meanG = inputSpec.mean[1]
        val meanB = inputSpec.mean[2]
        val invStdR = 1f / inputSpec.std[0]
        val invStdG = 1f / inputSpec.std[1]
        val invStdB = 1f / inputSpec.std[2]

        val yMax = yPlane.size - 1
        val uMax = uPlane.size - 1
        val vMax = vPlane.size - 1

        for (dy in 0 until targetHeight) {
            val sy = (dy * srcHeight) / targetHeight
            val yRowOffset = sy * yRowStride
            val uvRowOffset = (sy shr 1) * uvRowStride

            for (dx in 0 until targetWidth) {
                val sx = (dx * srcWidth) / targetWidth
                val yIdx = (yRowOffset + sx).coerceIn(0, yMax)
                val uvIdx = uvRowOffset + (sx shr 1) * uvPixelStride

                val y = yPlane[yIdx].toInt() and 0xFF
                val u = (uPlane[uvIdx.coerceIn(0, uMax)].toInt() and 0xFF) - 128
                val v = (vPlane[uvIdx.coerceIn(0, vMax)].toInt() and 0xFF) - 128

                val r = (y + ((1436 * v) shr 10)).coerceIn(0, 255)
                val g = (y - ((352 * u + 731 * v) shr 10)).coerceIn(0, 255)
                val b = (y + ((1815 * u) shr 10)).coerceIn(0, 255)

                outBuffer.put((r - meanR) * invStdR)
                outBuffer.put((g - meanG) * invStdG)
                outBuffer.put((b - meanB) * invStdB)
            }
        }
        outBuffer.flip()
    }

    /**
     * Converts YUV_420_888 planes into an RGB FloatArray scaled to [0f, 1f] (if [normalize] = true)
     * or [0f, 255f] (if [normalize] = false). Uses nearest-neighbor resampling for low latency.
     */
    fun convertToFloatRgb(
        yPlane: ByteArray,
        uPlane: ByteArray,
        vPlane: ByteArray,
        srcWidth: Int,
        srcHeight: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        outBuffer: FloatArray,
        normalize: Boolean = true
    ) {
        require(outBuffer.size == expectedBufferSize) {
            "Output buffer size ${outBuffer.size} != expected $expectedBufferSize"
        }
        val scale = if (normalize) INV_255 else 1f
        val yMax = yPlane.size - 1
        val uMax = uPlane.size - 1
        val vMax = vPlane.size - 1

        var outIdx = 0
        for (dy in 0 until targetHeight) {
            val sy = (dy * srcHeight) / targetHeight
            val yRowOffset = sy * yRowStride
            val uvRowOffset = (sy shr 1) * uvRowStride

            for (dx in 0 until targetWidth) {
                val sx = (dx * srcWidth) / targetWidth
                val yIdx = (yRowOffset + sx).coerceIn(0, yMax)
                val uvIdx = uvRowOffset + (sx shr 1) * uvPixelStride

                val y = yPlane[yIdx].toInt() and 0xFF
                val u = (uPlane[uvIdx.coerceIn(0, uMax)].toInt() and 0xFF) - 128
                val v = (vPlane[uvIdx.coerceIn(0, vMax)].toInt() and 0xFF) - 128

                val r = (y + ((1436 * v) shr 10)).coerceIn(0, 255)
                val g = (y - ((352 * u + 731 * v) shr 10)).coerceIn(0, 255)
                val b = (y + ((1815 * u) shr 10)).coerceIn(0, 255)

                outBuffer[outIdx++] = r * scale
                outBuffer[outIdx++] = g * scale
                outBuffer[outIdx++] = b * scale
            }
        }
    }

    /**
     * Converts YUV_420_888 planes into an unsigned-byte RGB buffer (length = W * H * 3).
     */
    fun convertToByteRgb(
        yPlane: ByteArray,
        uPlane: ByteArray,
        vPlane: ByteArray,
        srcWidth: Int,
        srcHeight: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        outBuffer: ByteArray
    ) {
        require(outBuffer.size == expectedBufferSize) {
            "Output buffer size ${outBuffer.size} != expected $expectedBufferSize"
        }
        val yMax = yPlane.size - 1
        val uMax = uPlane.size - 1
        val vMax = vPlane.size - 1

        var outIdx = 0
        for (dy in 0 until targetHeight) {
            val sy = (dy * srcHeight) / targetHeight
            val yRowOffset = sy * yRowStride
            val uvRowOffset = (sy shr 1) * uvRowStride

            for (dx in 0 until targetWidth) {
                val sx = (dx * srcWidth) / targetWidth
                val yIdx = (yRowOffset + sx).coerceIn(0, yMax)
                val uvIdx = uvRowOffset + (sx shr 1) * uvPixelStride

                val y = yPlane[yIdx].toInt() and 0xFF
                val u = (uPlane[uvIdx.coerceIn(0, uMax)].toInt() and 0xFF) - 128
                val v = (vPlane[uvIdx.coerceIn(0, vMax)].toInt() and 0xFF) - 128

                val r = (y + ((1436 * v) shr 10)).coerceIn(0, 255)
                val g = (y - ((352 * u + 731 * v) shr 10)).coerceIn(0, 255)
                val b = (y + ((1815 * u) shr 10)).coerceIn(0, 255)

                outBuffer[outIdx++] = r.toByte()
                outBuffer[outIdx++] = g.toByte()
                outBuffer[outIdx++] = b.toByte()
            }
        }
    }

    companion object {
        private const val INV_255 = 1f / 255f
    }
}
