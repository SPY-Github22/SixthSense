package com.sixthsense.app.perception

/**
 * Defines input tensor layout and normalization parameters for a LiteRT vision model.
 */
data class ModelInputSpec(
    val width: Int,
    val height: Int,
    val isQuantizedUint8: Boolean = false,
    val mean: FloatArray = floatArrayOf(0f, 0f, 0f),
    val std: FloatArray = floatArrayOf(255f, 255f, 255f)
) {
    init {
        require(width > 0 && height > 0) { "ModelInputSpec dimensions must be positive: ${width}x$height" }
        require(mean.size == 3 && std.size == 3) { "mean and std must have exactly 3 RGB entries" }
        require(std.all { it != 0f && it.isFinite() }) { "std entries must be finite and non-zero" }
    }

    val elementCount: Int get() = width * height * 3

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ModelInputSpec) return false
        return width == other.width &&
            height == other.height &&
            isQuantizedUint8 == other.isQuantizedUint8 &&
            mean.contentEquals(other.mean) &&
            std.contentEquals(other.std)
    }

    override fun hashCode(): Int {
        var result = width
        result = 31 * result + height
        result = 31 * result + isQuantizedUint8.hashCode()
        result = 31 * result + mean.contentHashCode()
        result = 31 * result + std.contentHashCode()
        return result
    }

    companion object {
        /** Standard MiDaS Small / Depth Anything V2 Small input layout (256x256 RGB FLOAT32, ImageNet norm). */
        val MIDAS_SMALL_256 = ModelInputSpec(
            width = 256,
            height = 256,
            isQuantizedUint8 = false,
            mean = floatArrayOf(123.675f, 116.28f, 103.53f),
            std = floatArrayOf(58.395f, 57.12f, 57.375f)
        )

        /** Standard SSD-MobileNet v1 INT8 COCO input layout with built-in NMS (300x300 RGB UINT8). */
        val SSD_MOBILENET_300_UINT8 = ModelInputSpec(
            width = 300,
            height = 300,
            isQuantizedUint8 = true
        )

        /** Standard SSD-MobileNet / EfficientDet-Lite0 INT8 input layout (320x320 RGB UINT8). */
        val SSD_MOBILENET_320_UINT8 = ModelInputSpec(
            width = 320,
            height = 320,
            isQuantizedUint8 = true
        )
    }
}
