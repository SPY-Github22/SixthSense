package com.sixthsense.app.perception

import android.content.Context
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.ImuState
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Pure-logic frame throttling policy enforcing walking FPS cap (15-20 FPS),
 * stationary 2 FPS cap, and luminance frame-change gating.
 */
class FrameThrottlePolicy(
    private val walkingFps: Int = AppConfig.TARGET_FPS,
    private val stationaryFps: Int = AppConfig.STATIONARY_FPS,
    private val changeGate: FrameChangeGate = FrameChangeGate()
) {
    private var lastProcessedMs: Long = Long.MIN_VALUE

    fun shouldProcessFrame(
        yPlane: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int = width,
        imuState: ImuState,
        timestampMs: Long
    ): Boolean {
        val targetFps = if (imuState.isStationary) stationaryFps else walkingFps
        val minIntervalMs = 1000L / targetFps.coerceAtLeast(1)

        if (lastProcessedMs != Long.MIN_VALUE && (timestampMs - lastProcessedMs) < minIntervalMs) {
            return false
        }

        val gatePassed = changeGate.shouldProcess(
            yPlane = yPlane,
            width = width,
            height = height,
            rowStride = rowStride,
            timestampMs = timestampMs
        )
        if (!gatePassed) return false

        lastProcessedMs = timestampMs
        return true
    }

    fun reset() {
        lastProcessedMs = Long.MIN_VALUE
        changeGate.reset()
    }
}

/**
 * CameraX pipeline configured at 640x480 YUV_420_888 with KEEP_ONLY_LATEST backpressure.
 * Guarantees ImageProxy.close() is invoked inside a finally block on every code path.
 */
class CameraPipelineManager(
    private val throttlePolicy: FrameThrottlePolicy = FrameThrottlePolicy(),
    private val imuStateProvider: () -> ImuState = { ImuState() },
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val onFrame: (ImageProxy, ImuState) -> Unit
) {
    private var cameraProvider: ProcessCameraProvider? = null
    private var analyzerExecutor: ExecutorService? = null
    private var yBuffer: ByteArray = ByteArray(AppConfig.CAMERA_WIDTH * AppConfig.CAMERA_HEIGHT)

    @Volatile
    var latestJpegBytes: ByteArray? = null
        private set

    fun start(context: Context, lifecycleOwner: LifecycleOwner) {
        val executor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "SixthSenseCameraAnalyzer").apply { isDaemon = true }
        }
        analyzerExecutor = executor

        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(AppConfig.CAMERA_WIDTH, AppConfig.CAMERA_HEIGHT),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                    )
                )
                .build()

            val imageAnalysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(executor, createAnalyzer())
                }

            provider.unbindAll()
            provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                imageAnalysis
            )
        }, ContextCompat.getMainExecutor(context))
    }

    fun stop() {
        cameraProvider?.unbindAll()
        cameraProvider = null
        analyzerExecutor?.shutdownNow()
        analyzerExecutor = null
        throttlePolicy.reset()
    }

    internal fun createAnalyzer(): ImageAnalysis.Analyzer = ImageAnalysis.Analyzer { imageProxy ->
        try {
            val imuState = imuStateProvider()
            val yPlane = imageProxy.planes[0]
            val buffer = yPlane.buffer
            val size = buffer.remaining()
            if (yBuffer.size < size) {
                yBuffer = ByteArray(size)
            }
            buffer.rewind()
            buffer.get(yBuffer, 0, size)

            val shouldRun = throttlePolicy.shouldProcessFrame(
                yPlane = yBuffer,
                width = imageProxy.width,
                height = imageProxy.height,
                rowStride = yPlane.rowStride,
                imuState = imuState,
                timestampMs = clockMs()
            )
            if (shouldRun) {
                buffer.rewind()
                onFrame(imageProxy, imuState)
            }
        } finally {
            imageProxy.close()
        }
    }

    fun updateLatestJpegSnapshot(bytes: ByteArray) {
        latestJpegBytes = bytes
    }
}
