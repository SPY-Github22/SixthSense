package com.sixthsense.app.perception

import com.google.ai.edge.litert.Accelerator
import com.sixthsense.app.core.model.SpatialZone
import java.io.Closeable
import java.io.File

/**
 * Normalized bounding box coordinates in [0f, 1f].
 */
data class BoundingBox(
    val ymin: Float,
    val xmin: Float,
    val ymax: Float,
    val xmax: Float
) {
    fun clamped(): BoundingBox {
        val cYmin = ymin.takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
        val cXmin = xmin.takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
        val cYmax = ymax.takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
        val cXmax = xmax.takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
        return BoundingBox(
            ymin = minOf(cYmin, cYmax),
            xmin = minOf(cXmin, cXmax),
            ymax = maxOf(cYmin, cYmax),
            xmax = maxOf(cXmin, cXmax)
        )
    }

    val centerX: Float get() = (xmin + xmax) * 0.5f
    val centerY: Float get() = (ymin + ymax) * 0.5f
    val width: Float get() = (xmax - xmin).coerceAtLeast(0f)
    val height: Float get() = (ymax - ymin).coerceAtLeast(0f)
}

data class DetectedObstacle(
    val zone: SpatialZone,
    val label: String,
    val confidence: Float,
    val classId: Int = -1,
    val boundingBox: BoundingBox? = null
)

interface ObstacleDetector : Closeable {
    val isReady: Boolean
    val isRealModel: Boolean
    val activeAccelerator: Accelerator?
    val inputSpec: ModelInputSpec
    fun initialize()
    fun detect(rgbInput: FloatArray): List<DetectedObstacle>
    fun detectUint8(rgbInput: ByteArray): List<DetectedObstacle> = emptyList()
}

/**
 * LiteRT 2.5.0 CompiledModel obstacle detector supporting standard SSD-MobileNet /
 * EfficientDet-Lite0 INT8 layouts (320x320 RGB) with GPU->CPU fallback and buffer reuse.
 */
class LiteRtObstacleDetector(
    private val modelFile: File,
    override val inputSpec: ModelInputSpec = ModelInputSpec.SSD_MOBILENET_320_UINT8,
    private val modelLoader: CompiledModelLoader = LiteRtCompiledModelLoader(),
    private val confidenceThreshold: Float = 0.45f,
    private val logger: (String) -> Unit = {}
) : ObstacleDetector {

    private var modelHandle: CompiledModelHandle? = null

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

        val handle = try {
            logger("Attempting LiteRT obstacle model initialization with GPU accelerator")
            modelLoader.load(modelFile.absolutePath, Accelerator.GPU)
        } catch (gpuError: Throwable) {
            logger("GPU obstacle delegate unavailable (${gpuError.message}); falling back to CPU")
            modelLoader.load(modelFile.absolutePath, Accelerator.CPU)
        }
        modelHandle = handle
        logger("ObstacleDetector ready on ${handle.accelerator} (${inputSpec.width}x${inputSpec.height})")
    }

    override fun detect(rgbInput: FloatArray): List<DetectedObstacle> {
        val handle = checkNotNull(modelHandle) { "ObstacleDetector must be initialized before detect()" }
        val output = handle.runFloat(rgbInput)
        return parseCompactOutput(output)
    }

    override fun detectUint8(rgbInput: ByteArray): List<DetectedObstacle> {
        val handle = checkNotNull(modelHandle) { "ObstacleDetector must be initialized before detectUint8()" }
        val output = handle.runUint8(rgbInput)
        return parseCompactOutput(output)
    }

    private fun parseCompactOutput(scores: FloatArray): List<DetectedObstacle> {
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

    companion object {
        /** Subset of COCO pedestrian-critical labels for SSD-MobileNet / EfficientDet-Lite0. */
        val COCO_LABELS: Map<Int, String> = mapOf(
            0 to "person",
            1 to "bicycle",
            2 to "car",
            3 to "motorcycle",
            5 to "bus",
            7 to "truck",
            9 to "traffic light",
            10 to "fire hydrant",
            11 to "stop sign",
            13 to "bench",
            16 to "dog",
            19 to "cow",
            56 to "chair"
        )

        val HIGH_PRIORITY_CLASSES: Set<String> = setOf(
            "person", "bicycle", "motorcycle", "car", "bus", "truck", "cow"
        )

        /**
         * Parses standard SSD-MobileNet / EfficientDet-Lite0 flat output tensors:
         * - [boxes]: `[ymin, xmin, ymax, xmax]` * N normalized to `[0, 1]`
         * - [classes]: class IDs * N
         * - [scores]: confidence scores * N
         */
        fun parseSsdDetections(
            boxes: FloatArray,
            classes: FloatArray,
            scores: FloatArray,
            count: Int,
            confidenceThreshold: Float = 0.45f
        ): List<DetectedObstacle> {
            val safeCount = minOf(count, boxes.size / 4, classes.size, scores.size).coerceAtLeast(0)
            val results = mutableListOf<DetectedObstacle>()
            for (i in 0 until safeCount) {
                val score = scores[i]
                if (!score.isFinite() || score < confidenceThreshold) continue
                val base = i * 4
                val box = BoundingBox(
                    ymin = boxes[base],
                    xmin = boxes[base + 1],
                    ymax = boxes[base + 2],
                    xmax = boxes[base + 3]
                ).clamped()
                if (box.width <= 0.01f || box.height <= 0.01f) continue

                val classId = classes[i].toInt()
                val label = COCO_LABELS[classId] ?: "object_$classId"
                val zone = zoneForCenter(box.centerX, box.centerY)
                results += DetectedObstacle(
                    zone = zone,
                    label = label,
                    confidence = score.coerceIn(0f, 1f),
                    classId = classId,
                    boundingBox = box
                )
            }
            return results
        }

        fun zoneForCenter(cx: Float, cy: Float): SpatialZone {
            val x = cx.coerceIn(0f, 1f)
            val y = cy.coerceIn(0f, 1f)
            if (y < 0.25f && x in 0.20f..0.80f) return SpatialZone.UPPER_HEAD
            if (y > 0.75f && x in 0.20f..0.80f) return SpatialZone.LOWER_GROUND
            return when {
                x < 1f / 3f -> SpatialZone.LEFT
                x < 2f / 3f -> SpatialZone.CENTER
                else -> SpatialZone.RIGHT
            }
        }
    }
}

/**
 * Deterministic stub obstacle detector for tests and UI preview mode.
 */
class FakeObstacleDetector(
    private val preset: List<DetectedObstacle> = emptyList(),
    override val inputSpec: ModelInputSpec = ModelInputSpec.SSD_MOBILENET_320_UINT8
) : ObstacleDetector {
    override var isReady: Boolean = false
        private set
    override val isRealModel: Boolean = false
    override val activeAccelerator: Accelerator = Accelerator.CPU

    override fun initialize() {
        isReady = true
    }

    override fun detect(rgbInput: FloatArray): List<DetectedObstacle> {
        check(isReady) { "FakeObstacleDetector not initialized" }
        return preset
    }

    override fun detectUint8(rgbInput: ByteArray): List<DetectedObstacle> {
        check(isReady) { "FakeObstacleDetector not initialized" }
        return preset
    }

    override fun close() {
        isReady = false
    }
}
