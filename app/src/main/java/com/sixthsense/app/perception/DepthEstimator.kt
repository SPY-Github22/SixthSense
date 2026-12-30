package com.sixthsense.app.perception

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.sixthsense.app.core.model.DepthFrame
import java.io.Closeable
import java.io.File

/**
 * Abstraction over LiteRT CompiledModel so GPU->CPU fallback and buffer reuse
 * can be verified in pure JVM unit tests without native device libraries.
 */
interface CompiledModelHandle : Closeable {
    val accelerator: Accelerator
    fun createInputBufferCount(): Int
    fun createOutputBufferCount(): Int
    fun runFloat(input: FloatArray): FloatArray
    fun runUint8(input: ByteArray): FloatArray =
        throw UnsupportedOperationException("UINT8 inference not implemented by this handle")
    fun runUint8MultiOutput(input: ByteArray): List<FloatArray> =
        listOf(runUint8(input))
}

interface CompiledModelLoader {
    fun load(modelPath: String, accelerator: Accelerator): CompiledModelHandle
}

class LiteRtCompiledModelLoader : CompiledModelLoader {
    override fun load(modelPath: String, accelerator: Accelerator): CompiledModelHandle {
        val options = CompiledModel.Options(accelerator)
        val model = CompiledModel.create(modelPath, options)
        val inputBuffers: List<TensorBuffer> = model.createInputBuffers()
        val outputBuffers: List<TensorBuffer> = model.createOutputBuffers()
        return object : CompiledModelHandle {
            override val accelerator: Accelerator = accelerator

            override fun createInputBufferCount(): Int = inputBuffers.size

            override fun createOutputBufferCount(): Int = outputBuffers.size

            override fun runFloat(input: FloatArray): FloatArray {
                inputBuffers[0].writeFloat(input)
                model.run(inputBuffers, outputBuffers)
                return outputBuffers[0].readFloat()
            }

            override fun runUint8(input: ByteArray): FloatArray {
                inputBuffers[0].writeInt8(input)
                model.run(inputBuffers, outputBuffers)
                return outputBuffers[0].readFloat()
            }

            override fun runUint8MultiOutput(input: ByteArray): List<FloatArray> {
                inputBuffers[0].writeInt8(input)
                model.run(inputBuffers, outputBuffers)
                return outputBuffers.map { it.readFloat() }
            }

            override fun close() {
                inputBuffers.forEach { it.close() }
                outputBuffers.forEach { it.close() }
                model.close()
            }
        }
    }
}

interface DepthEstimator : Closeable {
    val isReady: Boolean
    val isRealModel: Boolean
    val activeAccelerator: Accelerator?
    val inputSpec: ModelInputSpec
    val calibrator: DepthCalibrator
    fun initialize()
    fun estimate(rgbInput: FloatArray, timestampNs: Long): DepthFrame
}

/**
 * LiteRT 2.5.0 CompiledModel monocular depth estimator.
 * Defaults to standard MiDaS Small / Depth Anything V2 Small tensor spec (256x256 RGB).
 * Attempts GPU acceleration first with automatic logged fallback to CPU.
 * Integrates [DepthCalibrator] and reuses pre-allocated output buffers on every frame.
 */
class LiteRtDepthEstimator(
    private val modelFile: File,
    val outputWidth: Int = DEFAULT_DEPTH_WIDTH,
    val outputHeight: Int = DEFAULT_DEPTH_HEIGHT,
    override val inputSpec: ModelInputSpec = ModelInputSpec.MIDAS_SMALL_256,
    override val calibrator: DepthCalibrator = DepthCalibrator(mode = DepthCalibrationMode.METRIC_DIRECT),
    private val modelLoader: CompiledModelLoader = LiteRtCompiledModelLoader(),
    private val preferCpu: Boolean = false,
    private val logger: (String) -> Unit = {}
) : DepthEstimator {

    private var modelHandle: CompiledModelHandle? = null
    private val reusableDepthMeters = FloatArray(outputWidth * outputHeight)

    @Volatile
    var lastRawOutput: FloatArray = FloatArray(0)
        private set

    override val isReady: Boolean
        get() = modelHandle != null

    override val isRealModel: Boolean = true

    override val activeAccelerator: Accelerator?
        get() = modelHandle?.accelerator

    override fun initialize() {
        if (modelHandle != null) return
        if (!modelFile.exists()) {
            throw ModelMissingException(modelFile.absolutePath)
        }

        val handle = if (preferCpu) {
            logger("Initializing LiteRT depth model on CPU/YNNPACK (avoiding Mali gralloc stall)")
            modelLoader.load(modelFile.absolutePath, Accelerator.CPU)
        } else {
            try {
                logger("Attempting LiteRT depth model initialization with GPU accelerator")
                modelLoader.load(modelFile.absolutePath, Accelerator.GPU)
            } catch (gpuError: Throwable) {
                logger("GPU depth delegate unavailable (${gpuError.message}); falling back to CPU")
                modelLoader.load(modelFile.absolutePath, Accelerator.CPU)
            }
        }
        modelHandle = handle
        logger("DepthEstimator ready on ${handle.accelerator} (${inputSpec.width}x${inputSpec.height})")
    }

    override fun estimate(rgbInput: FloatArray, timestampNs: Long): DepthFrame {
        val handle = checkNotNull(modelHandle) { "DepthEstimator must be initialized before estimate()" }
        val raw = handle.runFloat(rgbInput)
        lastRawOutput = raw
        calibrator.calibrateInPlace(raw, reusableDepthMeters)
        return DepthFrame(
            width = outputWidth,
            height = outputHeight,
            meters = reusableDepthMeters,
            timestampNs = timestampNs
        )
    }

    override fun close() {
        modelHandle?.close()
        modelHandle = null
    }

    companion object {
        const val DEFAULT_DEPTH_WIDTH = 256
        const val DEFAULT_DEPTH_HEIGHT = 256
    }
}

/**
 * Deterministic stub depth estimator for unit tests and dev preview without .tflite weights.
 */
class FakeDepthEstimator(
    private val outputWidth: Int = 64,
    private val outputHeight: Int = 48,
    private val defaultDepthM: Float = 3.5f,
    override val inputSpec: ModelInputSpec = ModelInputSpec(width = 64, height = 48),
    override val calibrator: DepthCalibrator = DepthCalibrator(mode = DepthCalibrationMode.METRIC_DIRECT)
) : DepthEstimator {
    private val buffer = FloatArray(outputWidth * outputHeight) { defaultDepthM }
    override var isReady: Boolean = false
        private set
    override val isRealModel: Boolean = false
    override val activeAccelerator: Accelerator = Accelerator.CPU

    var nextDepthM: Float
        get() = buffer.firstOrNull() ?: defaultDepthM
        set(value) {
            buffer.fill(value)
        }

    override fun initialize() {
        isReady = true
    }

    override fun estimate(rgbInput: FloatArray, timestampNs: Long): DepthFrame {
        check(isReady) { "FakeDepthEstimator not initialized" }
        return DepthFrame(outputWidth, outputHeight, buffer, timestampNs)
    }

    override fun close() {
        isReady = false
    }
}
