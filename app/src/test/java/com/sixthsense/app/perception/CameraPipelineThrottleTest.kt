package com.sixthsense.app.perception

import androidx.camera.core.ImageProxy
import com.sixthsense.app.core.model.ImuState
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class CameraPipelineThrottleTest {

    @Test
    fun identicalFramesRespectStationaryTwoFpsCapAndChangeGate() {
        val policy = FrameThrottlePolicy(
            walkingFps = 18,
            stationaryFps = 2,
            changeGate = FrameChangeGate(deltaThreshold = 4.5f, heartbeatIntervalMs = 500L)
        )
        val staticFrame = ByteArray(64 * 48) { 90 }
        val stationary = ImuState(isStationary = true)

        var processedCount = 0
        // Feed 30 identical frames at 30 FPS (33ms spacing, ~1 second total)
        for (i in 0 until 30) {
            val tsMs = i * 33L
            if (policy.shouldProcessFrame(staticFrame, 64, 48, 64, stationary, tsMs)) {
                processedCount++
            }
        }
        assertTrue(
            "Expected stationary 2 FPS cap on 1s of 30 FPS static frames (<= 2 processed), got $processedCount",
            processedCount <= 2
        )

        // Even with constantly changing scenes while stationary, cap strictly at 2 FPS
        policy.reset()
        var dynamicStationaryCount = 0
        for (i in 0 until 30) {
            val tsMs = i * 33L
            val changing = ByteArray(64 * 48) { ((i * 25) % 255).toByte() }
            if (policy.shouldProcessFrame(changing, 64, 48, 64, stationary, tsMs)) {
                dynamicStationaryCount++
            }
        }
        assertTrue(
            "Expected stationary dynamic frames capped at <= 2 FPS over 1s, got $dynamicStationaryCount",
            dynamicStationaryCount <= 2
        )
    }

    @Test
    fun imageProxyAlwaysClosedOnceEvenWhenCallbackThrows() {
        val buffer = ByteBuffer.wrap(ByteArray(64 * 48) { 100 })
        val yPlane = mockk<ImageProxy.PlaneProxy>(relaxed = true)
        every { yPlane.buffer } returns buffer
        every { yPlane.rowStride } returns 64

        val imageProxy = mockk<ImageProxy>(relaxed = true)
        every { imageProxy.width } returns 64
        every { imageProxy.height } returns 48
        every { imageProxy.planes } returns arrayOf(yPlane)

        val manager = CameraPipelineManager(
            throttlePolicy = FrameThrottlePolicy(),
            imuStateProvider = { ImuState(isStationary = false) },
            clockMs = { 1000L },
            onFrame = { _, _ -> throw IllegalStateException("Simulated perception failure") }
        )

        val analyzer = manager.createAnalyzer()
        var threw = false
        try {
            analyzer.analyze(imageProxy)
        } catch (_: IllegalStateException) {
            threw = true
        }

        assertTrue("Expected exception to propagate cleanly", threw)
        verify(exactly = 1) { imageProxy.close() }
    }
}
