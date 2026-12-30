package com.sixthsense.app.perception

import com.google.ai.edge.litert.Accelerator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class DepthEstimatorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test(expected = ModelMissingException::class)
    fun missingModelThrowsTypedModelMissingException() {
        val missing = File(tempFolder.root, "does_not_exist.tflite")
        val estimator = LiteRtDepthEstimator(missing)
        estimator.initialize()
    }

    @Test
    fun fallsBackToCpuWhenGpuInitializationThrowsAndReusesHandle() {
        val modelFile = tempFolder.newFile("depth_int8.tflite")
        var gpuAttempts = 0
        var cpuAttempts = 0
        var runCount = 0
        val logs = mutableListOf<String>()

        val fakeLoader = object : CompiledModelLoader {
            override fun load(modelPath: String, accelerator: Accelerator): CompiledModelHandle {
                if (accelerator == Accelerator.GPU) {
                    gpuAttempts++
                    throw UnsupportedOperationException("OpenCL unavailable")
                }
                cpuAttempts++
                return object : CompiledModelHandle {
                    override val accelerator: Accelerator = Accelerator.CPU
                    override fun createInputBufferCount(): Int = 1
                    override fun createOutputBufferCount(): Int = 1
                    override fun runFloat(input: FloatArray): FloatArray {
                        runCount++
                        return FloatArray(64 * 48) { 1.5f }
                    }
                    override fun close() = Unit
                }
            }
        }

        val estimator = LiteRtDepthEstimator(
            modelFile = modelFile,
            outputWidth = 64,
            outputHeight = 48,
            modelLoader = fakeLoader,
            logger = { logs += it }
        )
        estimator.initialize()

        assertTrue(estimator.isReady)
        assertEquals(Accelerator.CPU, estimator.activeAccelerator)
        assertEquals(1, gpuAttempts)
        assertEquals(1, cpuAttempts)
        assertTrue(logs.any { it.contains("falling back to CPU", ignoreCase = true) })

        val input = FloatArray(64 * 48 * 3)
        repeat(5) {
            val frame = estimator.estimate(input, it.toLong())
            assertEquals(1.5f, frame.meters[0], 0.001f)
        }
        assertEquals(5, runCount)
        assertEquals(1, cpuAttempts) // Loaded once and reused
        estimator.close()
    }
}
