package com.sixthsense.app.perception

/**
 * Thrown when a required on-device LiteRT model file is absent from filesDir/models/.
 */
class ModelMissingException(
    val modelPath: String,
    message: String = "Required model file is missing at: $modelPath"
) : IllegalStateException(message)
