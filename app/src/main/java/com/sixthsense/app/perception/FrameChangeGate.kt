package com.sixthsense.app.perception

import com.sixthsense.app.core.config.AppConfig
import kotlin.math.abs

/**
 * Downsampled 32x24 luminance mean-absolute-difference gate.
 * Skips redundant static frames unless the heartbeat interval has elapsed.
 * Reuses internal grid buffers to avoid per-frame allocations.
 */
class FrameChangeGate(
    private val gridWidth: Int = AppConfig.FRAME_GATE_GRID_WIDTH,
    private val gridHeight: Int = AppConfig.FRAME_GATE_GRID_HEIGHT,
    private val deltaThreshold: Float = AppConfig.FRAME_GATE_DELTA_THRESHOLD,
    private val heartbeatIntervalMs: Long = AppConfig.FRAME_GATE_HEARTBEAT_MS
) {
    private val prevGrid = IntArray(gridWidth * gridHeight)
    private val currGrid = IntArray(gridWidth * gridHeight)
    private var hasPreviousFrame: Boolean = false
    private var lastAcceptedTimeMs: Long = Long.MIN_VALUE

    /**
     * Evaluates a Y-plane luminance buffer (row-major, unsigned bytes 0..255).
     * @return true if the frame should be processed, false if redundant and skipped.
     */
    fun shouldProcess(
        yPlane: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int = width,
        timestampMs: Long
    ): Boolean {
        if (width <= 0 || height <= 0 || yPlane.isEmpty()) return false

        downsampleLuminance(yPlane, width, height, rowStride, currGrid)

        if (!hasPreviousFrame) {
            System.arraycopy(currGrid, 0, prevGrid, 0, currGrid.size)
            hasPreviousFrame = true
            lastAcceptedTimeMs = timestampMs
            return true
        }

        val elapsedMs = timestampMs - lastAcceptedTimeMs
        val meanDelta = computeMeanAbsDiff(prevGrid, currGrid)

        if (meanDelta >= deltaThreshold || elapsedMs >= heartbeatIntervalMs) {
            System.arraycopy(currGrid, 0, prevGrid, 0, currGrid.size)
            lastAcceptedTimeMs = timestampMs
            return true
        }

        return false
    }

    fun reset() {
        hasPreviousFrame = false
        lastAcceptedTimeMs = Long.MIN_VALUE
        prevGrid.fill(0)
        currGrid.fill(0)
    }

    private fun downsampleLuminance(
        yPlane: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int,
        out: IntArray
    ) {
        val maxIdx = yPlane.size - 1
        var outIdx = 0
        for (gy in 0 until gridHeight) {
            val srcY = (gy * height) / gridHeight
            val rowOffset = srcY * rowStride
            for (gx in 0 until gridWidth) {
                val srcX = (gx * width) / gridWidth
                val idx = (rowOffset + srcX).coerceIn(0, maxIdx)
                out[outIdx++] = yPlane[idx].toInt() and 0xFF
            }
        }
    }

    private fun computeMeanAbsDiff(a: IntArray, b: IntArray): Float {
        var sum = 0L
        for (i in a.indices) {
            sum += abs(a[i] - b[i])
        }
        return sum.toFloat() / a.size.toFloat()
    }
}
