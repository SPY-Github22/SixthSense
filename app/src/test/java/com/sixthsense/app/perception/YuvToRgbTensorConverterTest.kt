package com.sixthsense.app.perception

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.FloatBuffer

class YuvToRgbTensorConverterTest {

    private fun testSolidColor(targetR: Int, targetG: Int, targetB: Int) {
        val srcW = 16
        val srcH = 12
        val targetW = 8
        val targetH = 6

        val yVal = (0.299 * targetR + 0.587 * targetG + 0.114 * targetB).toInt().coerceIn(0, 255)
        val uVal = (-0.168736 * targetR - 0.331264 * targetG + 0.5 * targetB + 128).toInt().coerceIn(0, 255)
        val vVal = (0.5 * targetR - 0.418688 * targetG - 0.081312 * targetB + 128).toInt().coerceIn(0, 255)

        val yPlane = ByteArray(srcW * srcH) { yVal.toByte() }
        val uPlane = ByteArray((srcW / 2) * (srcH / 2)) { uVal.toByte() }
        val vPlane = ByteArray((srcW / 2) * (srcH / 2)) { vVal.toByte() }

        val converter = YuvToRgbTensorConverter(targetW, targetH)
        val out = FloatArray(converter.expectedBufferSize)

        converter.convertToFloatRgb(
            yPlane = yPlane,
            uPlane = uPlane,
            vPlane = vPlane,
            srcWidth = srcW,
            srcHeight = srcH,
            yRowStride = srcW,
            uvRowStride = srcW / 2,
            uvPixelStride = 1,
            outBuffer = out,
            normalize = false
        )

        assertEquals(targetW * targetH * 3, out.size)
        for (i in 0 until targetW * targetH) {
            val r = out[i * 3]
            val g = out[i * 3 + 1]
            val b = out[i * 3 + 2]
            assertEquals("R mismatch for ($targetR,$targetG,$targetB)", targetR.toFloat(), r, 2.0f)
            assertEquals("G mismatch for ($targetR,$targetG,$targetB)", targetG.toFloat(), g, 2.0f)
            assertEquals("B mismatch for ($targetR,$targetG,$targetB)", targetB.toFloat(), b, 2.0f)
        }
    }

    @Test
    fun solidColorYuvConvertsWithinTolerance() {
        testSolidColor(200, 40, 40)
        testSolidColor(40, 180, 50)
        testSolidColor(30, 60, 210)
        testSolidColor(128, 128, 128)
    }

    @Test
    fun uint8AndFloat32BufferModesWorkAt256And320WithBufferReuse() {
        val srcW = 640
        val srcH = 480
        val yPlane = ByteArray(srcW * srcH) { 128.toByte() }
        val uPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }
        val vPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }

        // 256x256 FLOAT32 normalized (MiDaS Small / Depth Anything V2 Small)
        val depthConverter = YuvToRgbTensorConverter(ModelInputSpec.MIDAS_SMALL_256)
        val floatBuf = FloatBuffer.allocate(depthConverter.expectedBufferSize)
        repeat(2) {
            depthConverter.convertIntoFloatBuffer(yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1, floatBuf)
            assertEquals(256 * 256 * 3, floatBuf.limit())
            assertTrue(floatBuf.get(0).isFinite())
        }

        // 320x320 UINT8 (SSD-MobileNet / EfficientDet-Lite0)
        val detConverter = YuvToRgbTensorConverter(ModelInputSpec.SSD_MOBILENET_320_UINT8)
        val byteBuf = ByteBuffer.allocateDirect(detConverter.expectedBufferSize)
        repeat(2) {
            detConverter.convertIntoByteBuffer(yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1, byteBuf)
            assertEquals(320 * 320 * 3, byteBuf.limit())
            val r = byteBuf.get(0).toInt() and 0xFF
            assertEquals(128, r)
        }
    }

    @Test
    fun benchmarkPreprocessingPlusAggregationUnder10msAverage() {
        val srcW = 640
        val srcH = 480
        val targetW = 64
        val targetH = 48

        val yPlane = ByteArray(srcW * srcH) { 110 }
        val uPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }
        val vPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }

        val converter = YuvToRgbTensorConverter(targetW, targetH)
        val rgbBuffer = FloatArray(converter.expectedBufferSize)
        val aggregator = SpatialZoneAggregator()
        val depthFrame = com.sixthsense.app.core.model.DepthFrame(
            width = targetW,
            height = targetH,
            meters = FloatArray(targetW * targetH) { 2.0f },
            timestampNs = 0L
        )
        val imu = com.sixthsense.app.core.model.ImuState(pitchDeg = -10f)

        repeat(10) {
            converter.convertToFloatRgb(yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1, rgbBuffer)
            aggregator.process(depthFrame, imu)
        }

        val startNs = System.nanoTime()
        val iterations = 100
        repeat(iterations) {
            converter.convertToFloatRgb(yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1, rgbBuffer)
            aggregator.process(depthFrame, imu)
        }
        val avgMs = (System.nanoTime() - startNs) / 1_000_000.0 / iterations
        assertTrue("Average preprocess+aggregate time ${avgMs}ms exceeded 10ms budget", avgMs < 10.0)
    }

    @Test
    fun rotation90MapsTopEdgeCorrectlyForPortraitCameraX() {
        val srcW = 4
        val srcH = 4
        // Put bright white on the RIGHT column (sx=3), black elsewhere.
        // After 90 deg clockwise rotation (portrait CameraX), RIGHT column maps to BOTTOM row (dy=3)!
        val yPlane = ByteArray(srcW * srcH) { idx -> if (idx % srcW == 3) 255.toByte() else 0 }
        val uPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }
        val vPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }

        val converter = YuvToRgbTensorConverter(4, 4)
        val out = FloatArray(converter.expectedBufferSize)
        converter.convertToFloatRgb(
            yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1,
            outBuffer = out, normalize = false, rotationDegrees = 90
        )

        val topLeftR = out[0]
        val bottomLeftR = out[(3 * 4 + 0) * 3]
        assertTrue("Top row should stay dark after 90° rotation, got $topLeftR", topLeftR < 10f)
        assertTrue("Bottom row should receive right-edge bright column after 90° rotation, got $bottomLeftR", bottomLeftR > 240f)
    }

    @Test
    fun normalizeWithSpecAppliesImageNetStatsForMidas() {
        val srcW = 8
        val srcH = 8
        val yPlane = ByteArray(srcW * srcH) { 128.toByte() }
        val uPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }
        val vPlane = ByteArray((srcW / 2) * (srcH / 2)) { 128.toByte() }

        val converter = YuvToRgbTensorConverter(ModelInputSpec.MIDAS_SMALL_256)
        val out = FloatArray(converter.expectedBufferSize)
        converter.convertToFloatRgb(
            yPlane, uPlane, vPlane, srcW, srcH, srcW, srcW / 2, 1,
            outBuffer = out,
            normalizeWithSpec = true
        )

        // Neutral gray RGB=(128,128,128) -> (128 - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        assertEquals((128f - 123.675f) / 58.395f, out[0], 0.05f)
        assertEquals((128f - 116.28f) / 57.12f, out[1], 0.05f)
        assertEquals((128f - 103.53f) / 57.375f, out[2], 0.05f)
    }
}
