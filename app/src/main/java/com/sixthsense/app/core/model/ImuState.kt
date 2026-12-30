package com.sixthsense.app.core.model

data class ImuState(
    val pitchDeg: Float = 0f,
    val rollDeg: Float = 0f,
    val accelVariance: Float = 0f,
    val isStationary: Boolean = false,
    val timestampNs: Long = 0L
)
