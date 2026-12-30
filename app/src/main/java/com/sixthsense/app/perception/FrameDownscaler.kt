package com.sixthsense.app.perception

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream

/**
 * Downscales camera JPEG snapshots to max 384x384 (quality 80) before passing to Gemma 4 E2B,
 * reducing vision-encoder prefill latency and memory pressure.
 */
object FrameDownscaler {
    const val DEFAULT_MAX_DIM: Int = 384
    const val DEFAULT_JPEG_QUALITY: Int = 80

    fun computeFitDimensions(srcWidth: Int, srcHeight: Int, maxDim: Int = DEFAULT_MAX_DIM): Pair<Int, Int> {
        if (srcWidth <= 0 || srcHeight <= 0 || maxDim <= 0) return maxDim.coerceAtLeast(1) to maxDim.coerceAtLeast(1)
        if (srcWidth <= maxDim && srcHeight <= maxDim) return srcWidth to srcHeight
        return if (srcWidth >= srcHeight) {
            val scaledH = ((srcHeight.toFloat() * maxDim) / srcWidth).toInt().coerceAtLeast(1)
            maxDim to scaledH
        } else {
            val scaledW = ((srcWidth.toFloat() * maxDim) / srcHeight).toInt().coerceAtLeast(1)
            scaledW to maxDim
        }
    }

    fun downscaleJpeg(
        jpegBytes: ByteArray,
        maxDim: Int = DEFAULT_MAX_DIM,
        quality: Int = DEFAULT_JPEG_QUALITY
    ): ByteArray {
        val original = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size) ?: return jpegBytes
        val (targetW, targetH) = computeFitDimensions(original.width, original.height, maxDim)
        val scaled = if (targetW == original.width && targetH == original.height) {
            original
        } else {
            Bitmap.createScaledBitmap(original, targetW, targetH, true)
        }
        return try {
            ByteArrayOutputStream().use { out ->
                scaled.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(40, 100), out)
                out.toByteArray()
            }
        } finally {
            if (scaled !== original) scaled.recycle()
            original.recycle()
        }
    }
}
