package com.sixthsense.app.perception

import com.google.ai.edge.litert.Accelerator
import com.sixthsense.app.core.model.SpatialZone
import java.io.Closeable
import java.io.File

data class DetectedObstacle(
    val zone: SpatialZone,
    val label: String,
    val confidence: Float
)

interface ObstacleDetector : Closeable {
    val isReady: Boolean
    val activeAccelerator: Accelerator?
    fun initialize()
    fun detect(rgbInput: FloatArray): List<DetectedObstacle>
}

/**
 * LiteRT 2.5.0 CompiledModel obstacle detector with GPU->CPU fallback and buffer reuse.
 */
class LiteRtObstacleDetector(
    private val modelFile: File,
    private val modelLoader: CompiledModelLoader = LiteRtCompiledModelLoader(),
    private val confidenceThreshold: Float = 0.45f,
    private val logger: (String) -> Unit = {}
) : ObstacleDetector {

    private var modelHandle: CompiledModelHandle? = null

    override val isReady: Boolean
        get() = modelHandle != null

    override val activeAccelerator: Accelerator?
        get() = modelHandle?.accelerator

    override fun initialize() {
        if (modelHandle != null) return
        if (!modelFile.exists()) {
            throw ModelMissingException(modelFile.absolutePath)
        }

        val handle = try {
            logger("Attempting LiteRT obstacle model initialization with GPU accelerator")
            modelLoader.load(modelFile.absolutePath, Accelerator.GPU)
        } catch (gpuError: Throwable) {
            logger("GPU obstacle delegate unavailable (${gpuError.message}); falling back to CPU")
            modelLoader.load(modelFile.absolutePath, Accelerator.CPU)
        }
        modelHandle = handle
        logger("ObstacleDetector ready on ${handle.accelerator}")
    }

    override fun detect(rgbInput: FloatArray): List<DetectedObstacle> {
        val handle = checkNotNull(modelHandle) { "ObstacleDetector must be initialized before detect()" }
        val scores = handle.runFloat(rgbInput)
        // Compact 5-zone confidence output vector contract: [UPPER_HEAD, LEFT, CENTER, RIGHT, LOWER_GROUND]
        val zoneOrder = listOf(
            SpatialZone.UPPER_HEAD,
            SpatialZone.LEFT,
            SpatialZone.CENTER,
            SpatialZone.RIGHT,
            SpatialZone.LOWER_GROUND
        )
        val results = mutableListOf<DetectedObstacle>()
        val count = minOf(scores.size, zoneOrder.size)
        for (i in 0 until count) {
            val score = scores[i]
            if (score.isFinite() && score >= confidenceThreshold) {
                results += DetectedObstacle(
                    zone = zoneOrder[i],
                    label = "obstacle",
                    confidence = score.coerceIn(0f, 1f)
                )
            }
        }
        return results
    }

    override fun close() {
        modelHandle?.close()
        modelHandle = null
    }
}

/**
 * Deterministic stub obstacle detector for tests and UI preview mode.
 */
class FakeObstacleDetector(
    private val preset: List<DetectedObstacle> = emptyList()
) : ObstacleDetector {
    override var isReady: Boolean = false
        private set
    override val activeAccelerator: Accelerator = Accelerator.CPU

    override fun initialize() {
        isReady = true
    }

    override fun detect(rgbInput: FloatArray): List<DetectedObstacle> {
        check(isReady) { "FakeObstacleDetector not initialized" }
        return preset
    }

    override fun close() {
        isReady = false
    }
}
