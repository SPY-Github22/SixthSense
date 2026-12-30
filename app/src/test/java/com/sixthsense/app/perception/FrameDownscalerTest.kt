package com.sixthsense.app.perception

import org.junit.Assert.assertEquals
import org.junit.Test

class FrameDownscalerTest {

    @Test
    fun computesAspectPreserving384Bounds() {
        assertEquals(384 to 288, FrameDownscaler.computeFitDimensions(640, 480, 384))
        assertEquals(288 to 384, FrameDownscaler.computeFitDimensions(480, 640, 384))
        assertEquals(384 to 384, FrameDownscaler.computeFitDimensions(1024, 1024, 384))
        assertEquals(256 to 192, FrameDownscaler.computeFitDimensions(256, 192, 384))
    }
}
