package com.sixthsense.app.core.model

data class DepthFrame(
    val width: Int,
    val height: Int,
    val meters: FloatArray,
    val timestampNs: Long
) {
    init {
        require(width > 0 && height > 0) { "DepthFrame dimensions must be positive: ${width}x$height" }
        require(meters.size == width * height) {
            "DepthFrame buffer size ${meters.size} does not match ${width}x$height"
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DepthFrame) return false
        return width == other.width &&
            height == other.height &&
            timestampNs == other.timestampNs &&
            meters.contentEquals(other.meters)
    }

    override fun hashCode(): Int {
        var result = width
        result = 31 * result + height
        result = 31 * result + meters.contentHashCode()
        result = 31 * result + timestampNs.hashCode()
        return result
    }
}
