package com.sixthsense.app.core.model

data class HazardEvent(
    val zone: SpatialZone,
    val type: HazardType,
    val distanceM: Float,
    val confidence: Float,
    val timestampNs: Long
)
