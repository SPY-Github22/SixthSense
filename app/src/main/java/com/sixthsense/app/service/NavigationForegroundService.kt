package com.sixthsense.app.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Build
import android.os.IBinder
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.sixthsense.app.MainActivity
import com.sixthsense.app.R
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.guidance.CompassGeoMath
import com.sixthsense.app.guidance.GuidanceInstruction
import com.sixthsense.app.guidance.LateralClearancePlanner
import com.sixthsense.app.guidance.NavigationGoal
import com.sixthsense.app.guidance.PathGuidanceEngine
import com.sixthsense.app.guidance.SteeringAction
import com.sixthsense.app.haptics.HapticController
import com.sixthsense.app.haptics.HapticVocabulary
import com.sixthsense.app.perception.CameraPipelineManager
import com.sixthsense.app.perception.DepthCalibrationMode
import com.sixthsense.app.perception.DepthCalibrator
import com.sixthsense.app.perception.DepthEstimator
import com.sixthsense.app.perception.FakeDepthEstimator
import com.sixthsense.app.perception.FakeObstacleDetector
import com.sixthsense.app.perception.FrameDownscaler
import com.sixthsense.app.perception.FrameQuality
import com.sixthsense.app.perception.FrameQualityGate
import com.sixthsense.app.perception.FrameThrottlePolicy
import com.sixthsense.app.perception.HazardFusionEngine
import com.sixthsense.app.perception.LiteRtDepthEstimator
import com.sixthsense.app.perception.LiteRtObstacleDetector
import com.sixthsense.app.perception.ObstacleDetector
import com.sixthsense.app.perception.SpatialZoneAggregator
import com.sixthsense.app.perception.YuvToRgbTensorConverter
import com.sixthsense.app.reasoning.SherpaOnnxLoader
import com.sixthsense.app.sensors.AudioRoute
import com.sixthsense.app.sensors.HeadingTracker
import com.sixthsense.app.sensors.ImuFusionEngine
import com.sixthsense.app.sensors.ProximityAudioRouter
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.Executors

data class NavigationTelemetry(
    val isRunning: Boolean = false,
    val fps: Float = 0f,
    val latencyMs: Float = 0f,
    val imuState: ImuState = ImuState(),
    val zoneDistancesM: Map<SpatialZone, Float> = SpatialZone.entries.associateWith { Float.POSITIVE_INFINITY },
    val activeHazard: HazardEvent? = null,
    val audioRoute: AudioRoute = AudioRoute.HELD_PRIVATE,
    val usingFallbackModel: Boolean = false,
    val isDepthReal: Boolean = false,
    val isObstacleReal: Boolean = false,
    val isAsrReady: Boolean = false,
    val hapticsSupportsPrimitives: Boolean = false,
    val calibrationScale: Float = DepthCalibrator.DEFAULT_SCALE,
    val suppressionReason: String = "NO_HAZARD",
    val bypassStationaryGate: Boolean = false,
    val headingDeg: Float = 0f,
    val guidanceAction: SteeringAction = SteeringAction.HOLD_STATIONARY,
    val guidanceText: String = "Tap Start Navigation to begin.",
    val activeGoalLabel: String? = null,
    val lastError: String? = null
)

/**
 * Persistent foreground service (camera|microphone) owning the continuous Layer 1 safety loop
 * so haptic spatial navigation survives screen lock and pocket dimming.
 *
 * Guarantees:
 * - Calls startForeground() immediately without blocking the main thread on model loading.
 * - Loads LiteRT .tflite models on a background thread with dry-run shape validation and CPU fallback.
 * - Catches all per-frame inference errors cleanly so a bad frame or model never kills the process.
 */
class NavigationForegroundService : Service(), LifecycleOwner {

    private val lifecycleRegistry = LifecycleRegistry(this)
    override val lifecycle: Lifecycle
        get() = lifecycleRegistry

    private lateinit var vibrator: Vibrator
    private lateinit var imuFusionEngine: ImuFusionEngine
    private lateinit var headingTracker: HeadingTracker
    private lateinit var clearancePlanner: LateralClearancePlanner
    private lateinit var pathGuidanceEngine: PathGuidanceEngine
    private lateinit var hapticController: HapticController
    private lateinit var proximityRouter: ProximityAudioRouter
    private lateinit var hapticVocabulary: HapticVocabulary
    private lateinit var zoneAggregator: SpatialZoneAggregator
    private lateinit var frameQualityGate: FrameQualityGate
    private lateinit var hazardFusionEngine: HazardFusionEngine
    private lateinit var cameraPipeline: CameraPipelineManager

    private val modelLoaderExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "SixthSenseModelLoader").apply { isDaemon = true }
    }

    @Volatile
    private var depthEstimator: DepthEstimator = FakeDepthEstimator().apply { initialize() }

    @Volatile
    private var obstacleDetector: ObstacleDetector = FakeObstacleDetector().apply { initialize() }

    @Volatile
    private var yuvConverter: YuvToRgbTensorConverter = YuvToRgbTensorConverter(depthEstimator.inputSpec)

    @Volatile
    private var rgbBuffer: FloatArray = FloatArray(yuvConverter.expectedBufferSize)

    @Volatile
    private var detConverter: YuvToRgbTensorConverter = YuvToRgbTensorConverter(obstacleDetector.inputSpec)

    @Volatile
    private var detByteBuffer: ByteArray = ByteArray(detConverter.expectedBufferSize)

    private var yPlaneBuf: ByteArray = ByteArray(0)
    private var uPlaneBuf: ByteArray = ByteArray(0)
    private var vPlaneBuf: ByteArray = ByteArray(0)
    private var lastFrameTimeNs: Long = 0L
    private var lastJpegSnapshotMs: Long = 0L
    private var lastDiagLogMs: Long = 0L
    private var lastMidasLogMs: Long = 0L
    private var wasOccluded: Boolean = false
    private var autoCalibratedMiDaS: Boolean = false
    private var usingFallbackModel: Boolean = true
    private var isStarted: Boolean = false

    override fun onCreate() {
        super.onCreate()
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        createNotificationChannel()

        vibrator = resolveVibrator(this)
        hapticVocabulary = HapticVocabulary(vibrator)
        hapticController = HapticController(vibrator, hapticVocabulary)
        imuFusionEngine = ImuFusionEngine(this)
        headingTracker = HeadingTracker(this)
        proximityRouter = ProximityAudioRouter.create(this)
        zoneAggregator = SpatialZoneAggregator(dropOffDeltaMeters = 0.65f)
        frameQualityGate = FrameQualityGate()
        hazardFusionEngine = HazardFusionEngine()
        clearancePlanner = LateralClearancePlanner()
        pathGuidanceEngine = PathGuidanceEngine(
            minGlobalSpokenGapMs = 2_200L,
            obstacleRepeatMs = 4_200L,
            minConfirmCount = 2,
            headAlertDistanceM = 1.35f,
            avoidOverheadWhenClear = true,
            clearancePlanner = clearancePlanner
        )
        activeCalibrator = depthEstimator.calibrator

        cameraPipeline = CameraPipelineManager(
            throttlePolicy = FrameThrottlePolicy(),
            imuStateProvider = { imuFusionEngine.imuState.value },
            onFrame = { imageProxy, imu -> processCameraFrame(imageProxy, imu) }
        )

        val modelsDir = File(filesDir, AppConfig.MODELS_DIR_NAME)
        val asrDir = File(modelsDir, "asr")
        val asrReady = SherpaOnnxLoader.isAarPresent() && SherpaOnnxLoader.hasAsrModels(asrDir)
        _telemetry.value = _telemetry.value.copy(
            isAsrReady = asrReady,
            hapticsSupportsPrimitives = hapticVocabulary.supportsPrimitives,
            calibrationScale = depthEstimator.calibrator.scale
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == AppConfig.ACTION_STOP_SERVICE) {
            stopNavigationAndSelf()
            return START_NOT_STICKY
        }

        if (!isStarted) {
            isStarted = true
        try {
            startAsForeground()
        } catch (se: SecurityException) {
            Log.e(TAG, "Foreground service SecurityException", se)
            isStarted = false
            _telemetry.value = _telemetry.value.copy(
                isRunning = false,
                lastError = "Permission error: ${se.message}"
            )
            stopSelf()
            return START_NOT_STICKY
        }
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

            try {
                vibrator.vibrate(VibrationEffect.createOneShot(60L, 220))
            } catch (_: Throwable) {
                // Non-fatal
            }

            imuFusionEngine.start()
            headingTracker.start()
            frameQualityGate.reset()
            wasOccluded = false
            pathGuidanceEngine.reset()
            proximityRouter.start()
            try {
                cameraPipeline.start(this, this)
            } catch (t: Throwable) {
                Log.e(TAG, "CameraX start failed", t)
            }

            _telemetry.value = _telemetry.value.copy(
                isRunning = true,
                usingFallbackModel = usingFallbackModel,
                isDepthReal = depthEstimator.isRealModel,
                isObstacleReal = obstacleDetector.isRealModel,
                audioRoute = proximityRouter.currentRoute.value
            )

            loadModelsInBackground()
        }
        return START_STICKY
    }

    private fun loadModelsInBackground() {
        val modelsDir = File(filesDir, AppConfig.MODELS_DIR_NAME)
        val depthModelFile = File(modelsDir, AppConfig.DEPTH_MODEL_FILENAME)
        val obstacleModelFile = File(modelsDir, AppConfig.OBSTACLE_MODEL_FILENAME)

        modelLoaderExecutor.execute {
            // Load Depth model off the main thread and verify input shape with a dry-run warmup
            val loadedDepth = initDepthEstimatorSafely(depthModelFile)
            val newConverter = YuvToRgbTensorConverter(loadedDepth.inputSpec)
            val newRgbBuf = FloatArray(newConverter.expectedBufferSize)

            val previousDepth = depthEstimator
            yuvConverter = newConverter
            rgbBuffer = newRgbBuf
            depthEstimator = loadedDepth
            activeCalibrator = loadedDepth.calibrator
            usingFallbackModel = !loadedDepth.isRealModel
            if (previousDepth !== loadedDepth) {
                try {
                    previousDepth.close()
                } catch (_: Throwable) {
                }
            }

            // Load Obstacle model off the main thread
            val loadedObstacle = initObstacleDetectorSafely(obstacleModelFile)
            val newDetConverter = YuvToRgbTensorConverter(loadedObstacle.inputSpec)
            val newDetBuf = ByteArray(newDetConverter.expectedBufferSize)
            val previousObstacle = obstacleDetector
            detConverter = newDetConverter
            detByteBuffer = newDetBuf
            obstacleDetector = loadedObstacle
            if (previousObstacle !== loadedObstacle) {
                try {
                    previousObstacle.close()
                } catch (_: Throwable) {
                }
            }

            _telemetry.value = _telemetry.value.copy(
                usingFallbackModel = usingFallbackModel,
                isDepthReal = depthEstimator.isRealModel,
                isObstacleReal = obstacleDetector.isRealModel,
                calibrationScale = depthEstimator.calibrator.scale
            )
            Log.i(
                TAG,
                "Models ready: depthReal=${depthEstimator.isRealModel} (${depthEstimator.activeAccelerator}), " +
                    "obstacleReal=${obstacleDetector.isRealModel} (${obstacleDetector.activeAccelerator})"
            )
        }
    }

    private fun startAsForeground() {
        val notification = buildNotification()
        try {
            val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            } else {
                0
            }
            ServiceCompat.startForeground(this, AppConfig.FGS_NOTIFICATION_ID, notification, fgsType)
        } catch (t: Throwable) {
            Log.w(TAG, "Combined camera|microphone FGS failed (${t.message}); retrying camera-only")
            val cameraOnlyType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
            } else {
                0
            }
            ServiceCompat.startForeground(this, AppConfig.FGS_NOTIFICATION_ID, notification, cameraOnlyType)
        }
    }

    private fun processCameraFrame(imageProxy: ImageProxy, imuState: ImuState) {
        try {
            val startNs = System.nanoTime()

            val yPlane = imageProxy.planes[0]
            val uPlane = imageProxy.planes[1]
            val vPlane = imageProxy.planes[2]

            yPlaneBuf = copyPlane(yPlane, yPlaneBuf)
            uPlaneBuf = copyPlane(uPlane, uPlaneBuf)
            vPlaneBuf = copyPlane(vPlane, vPlaneBuf)

            val nowMs = startNs / 1_000_000L

            // Check camera occlusion / lens cover / pitch darkness BEFORE running depth or object models.
            // Prevents MiDaS from hallucinating fake obstacles/clear-path depth on a blocked lens
            // and protects autoCalibratedMiDaS from calibrating on garbage noise.
            val qualityResult = frameQualityGate.evaluate(
                yPlane = yPlaneBuf,
                width = imageProxy.width,
                height = imageProxy.height,
                rowStride = yPlane.rowStride
            )
            if (qualityResult.quality != FrameQuality.GOOD) {
                if (!wasOccluded) {
                    wasOccluded = true
                    hapticController.cancel()
                    try {
                        vibrator.vibrate(VibrationEffect.createOneShot(45L, 140))
                    } catch (_: Throwable) {
                    }
                }
                val currentHeading = headingTracker.headingDeg.value
                val guidance = pathGuidanceEngine.evaluate(
                    zoneDistancesM = emptyMap(),
                    hazards = emptyList(),
                    imuState = imuState,
                    bypassStationaryGate = bypassStationaryGate,
                    timestampMs = nowMs,
                    frameQuality = qualityResult.quality
                )
                if (guidance.shouldSpeak) {
                    _spokenGuidance.tryEmit(guidance.spokenText)
                }
                val endNs = System.nanoTime()
                val latencyMs = (endNs - startNs) / 1_000_000f
                val fps = if (lastFrameTimeNs > 0L && endNs > lastFrameTimeNs) {
                    1_000_000_000f / (endNs - lastFrameTimeNs).toFloat()
                } else {
                    0f
                }
                lastFrameTimeNs = endNs
                if (nowMs - lastDiagLogMs >= 1000L) {
                    lastDiagLogMs = nowMs
                    Log.d(
                        TAG,
                        "L1 quality=${qualityResult.quality} raw=${qualityResult.rawQuality} " +
                            "meanY=${String.format("%.1f", qualityResult.meanY)} " +
                            "stdY=${String.format("%.1f", qualityResult.stdY)} " +
                            "spread=${qualityResult.spreadY} steer=${guidance.action}"
                    )
                }
                _telemetry.value = NavigationTelemetry(
                    isRunning = true,
                    fps = fps,
                    latencyMs = latencyMs,
                    imuState = imuState,
                    zoneDistancesM = SpatialZone.entries.associateWith { Float.POSITIVE_INFINITY },
                    activeHazard = null,
                    audioRoute = proximityRouter.currentRoute.value,
                    usingFallbackModel = usingFallbackModel,
                    isDepthReal = depthEstimator.isRealModel,
                    isObstacleReal = obstacleDetector.isRealModel,
                    isAsrReady = _telemetry.value.isAsrReady,
                    hapticsSupportsPrimitives = hapticVocabulary.supportsPrimitives,
                    calibrationScale = depthEstimator.calibrator.scale,
                    suppressionReason = qualityResult.quality.name,
                    bypassStationaryGate = bypassStationaryGate,
                    headingDeg = currentHeading,
                    guidanceAction = guidance.action,
                    guidanceText = guidance.spokenText,
                    activeGoalLabel = activeGoal?.label
                )
                return
            }

            if (wasOccluded) {
                wasOccluded = false
                zoneAggregator.reset()
                Log.i(TAG, "Camera uncovered (meanY=${String.format("%.1f", qualityResult.meanY)} stdY=${String.format("%.1f", qualityResult.stdY)}); resuming perception")
            }

            // Always refresh JPEG snapshot periodically so Layer 2 ASK SCENE has a fresh frame
            if (nowMs - lastJpegSnapshotMs >= 500L) {
                lastJpegSnapshotMs = nowMs
                encodeSnapshotJpeg(yPlaneBuf, uPlaneBuf, vPlaneBuf, imageProxy.width, imageProxy.height)?.let { bytes ->
                    _latestFrameJpeg.value = bytes
                }
            }

            val converter = yuvConverter
            var localRgb = rgbBuffer
            if (localRgb.size != converter.expectedBufferSize) {
                localRgb = FloatArray(converter.expectedBufferSize)
                rgbBuffer = localRgb
            }

            val rotDeg = imageProxy.imageInfo.rotationDegrees
            converter.convertToFloatRgb(
                yPlane = yPlaneBuf,
                uPlane = uPlaneBuf,
                vPlane = vPlaneBuf,
                srcWidth = imageProxy.width,
                srcHeight = imageProxy.height,
                yRowStride = yPlane.rowStride,
                uvRowStride = uPlane.rowStride,
                uvPixelStride = uPlane.pixelStride,
                outBuffer = localRgb,
                rotationDegrees = rotDeg,
                normalizeWithSpec = true
            )

            val depthEstimatorLocal = depthEstimator
            val depthFrame = try {
                depthEstimatorLocal.estimate(localRgb, startNs)
            } catch (t: Throwable) {
                Log.e(TAG, "Depth inference failed; falling back to FakeDepthEstimator", t)
                val fallback = FakeDepthEstimator().apply { initialize() }
                depthEstimator = fallback
                usingFallbackModel = true
                fallback.estimate(localRgb, startNs)
            }

            // Auto-scale MiDaS v2.1 relative disparity (typically 100..1500) so the median scene maps to ~2.8m
            // instead of collapsing every zone into the 0.20m clamp!
            if (depthEstimatorLocal is LiteRtDepthEstimator && depthEstimatorLocal.lastRawOutput.isNotEmpty()) {
                val raw = depthEstimatorLocal.lastRawOutput
                val sampleStep = (raw.size / 256).coerceAtLeast(1)
                val samples = FloatArray((raw.size + sampleStep - 1) / sampleStep)
                var sCount = 0
                var minRaw = Float.POSITIVE_INFINITY
                var maxRaw = Float.NEGATIVE_INFINITY
                var idx = 0
                while (idx < raw.size && sCount < samples.size) {
                    val v = raw[idx]
                    if (v.isFinite() && v > 0f) {
                        samples[sCount++] = v
                        if (v < minRaw) minRaw = v
                        if (v > maxRaw) maxRaw = v
                    }
                    idx += sampleStep
                }
                if (sCount > 0) {
                    java.util.Arrays.sort(samples, 0, sCount)
                    val medianRaw = samples[sCount / 2]
                    lastLowerZoneMedianRaw = medianRaw
                    if (!autoCalibratedMiDaS && medianRaw > 20f && qualityResult.stdY >= 14f) {
                        // Calibrate strictly against the LOWER-ZONE ground band (y=75..95%, x=25..75%)
                        // mapped to ~2.18 m (1.15m / sin(32°)) instead of biasing the foreground 2x too close
                        // with the whole-frame wall/sky median!
                        val sideLen = kotlin.math.sqrt(raw.size.toDouble()).toInt().coerceAtLeast(1)
                        val lowerSamples = mutableListOf<Float>()
                        if (sideLen * sideLen == raw.size && sideLen >= 16) {
                            val y0 = (sideLen * 0.75f).toInt()
                            val y1 = (sideLen * 0.95f).toInt().coerceAtLeast(y0 + 1)
                            val x0 = (sideLen * 0.25f).toInt()
                            val x1 = (sideLen * 0.75f).toInt().coerceAtLeast(x0 + 1)
                            for (ry in y0 until y1 step 2) {
                                val rowOff = ry * sideLen
                                for (rx in x0 until x1 step 2) {
                                    val v = raw[rowOff + rx]
                                    if (v.isFinite() && v > 0f) lowerSamples.add(v)
                                }
                            }
                        }
                        val calDisparity = if (lowerSamples.size >= 16) {
                            lowerSamples.sort()
                            lowerSamples[lowerSamples.size / 2]
                        } else {
                            medianRaw
                        }
                        lastLowerZoneMedianRaw = calDisparity
                        depthEstimatorLocal.calibrator.calibrateFromGroundPlane(
                            lowerZoneMedianDisparity = calDisparity,
                            pitchDeg = -32f,
                            holdHeightMeters = 1.15f
                        )
                        Log.i(
                            TAG,
                            "Auto-calibrated MiDaS lower-ground scale=${depthEstimatorLocal.calibrator.scale} " +
                                "(lowerMed=$calDisparity, fullMed=$medianRaw, raw min=$minRaw max=$maxRaw)"
                        )
                        autoCalibratedMiDaS = true
                    }
                    if (nowMs - lastMidasLogMs >= 2000L) {
                        lastMidasLogMs = nowMs
                        Log.d(
                            TAG,
                            "MiDaS raw min=${String.format("%.1f", minRaw)} med=${String.format("%.1f", medianRaw)} " +
                                "max=${String.format("%.1f", maxRaw)} scale=${String.format("%.1f", depthEstimatorLocal.calibrator.scale)} " +
                                "stat=${imuState.isStationary} pitch=${String.format("%.1f", imuState.pitchDeg)} " +
                                "meanY=${String.format("%.0f", qualityResult.meanY)} stdY=${String.format("%.0f", qualityResult.stdY)}"
                        )
                    }
                }
            }

            // Run SSD-MobileNet object detection (rotated upright) to name exact obstacles in front
            val detections = if (obstacleDetector.isRealModel) {
                try {
                    val dConv = detConverter
                    var dBuf = detByteBuffer
                    if (dBuf.size != dConv.expectedBufferSize) {
                        dBuf = ByteArray(dConv.expectedBufferSize)
                        detByteBuffer = dBuf
                    }
                    dConv.convertToByteRgb(
                        yPlane = yPlaneBuf,
                        uPlane = uPlaneBuf,
                        vPlane = vPlaneBuf,
                        srcWidth = imageProxy.width,
                        srcHeight = imageProxy.height,
                        yRowStride = yPlane.rowStride,
                        uvRowStride = uPlane.rowStride,
                        uvPixelStride = uPlane.pixelStride,
                        outBuffer = dBuf,
                        rotationDegrees = rotDeg
                    )
                    obstacleDetector.detectUint8(dBuf)
                } catch (t: Throwable) {
                    Log.w(TAG, "Obstacle detect frame error: ${t.message}")
                    emptyList()
                }
            } else {
                emptyList()
            }

            val aggregation = zoneAggregator.process(depthFrame, imuState)
            val fusedHazards = hazardFusionEngine.fuse(detections, depthFrame, aggregation.hazards)
            val outcome = hapticController.dispatchHighestPriorityWithOutcome(
                events = fusedHazards,
                imuState = imuState,
                bypassStationaryGate = bypassStationaryGate
            )
            val dispatched = outcome.dispatched
            val currentHeading = headingTracker.headingDeg.value
            val goal = activeGoal
            val goalDelta = goal?.fixedBearingDeg?.let { targetBearing ->
                CompassGeoMath.normalizeAngleDelta(targetBearing, currentHeading)
            }
            val hProfile = clearancePlanner.computeHorizontalDepthProfile(depthFrame)
            val guidance: GuidanceInstruction = pathGuidanceEngine.evaluate(
                zoneDistancesM = aggregation.zoneDistancesM,
                hazards = fusedHazards,
                imuState = imuState,
                goalBearingDeltaDeg = goalDelta,
                goalDistanceM = goal?.remainingDistanceM,
                bypassStationaryGate = bypassStationaryGate,
                timestampMs = nowMs,
                detectedObstacles = detections,
                horizontalDepthProfile = hProfile,
                activeGoalLabel = goal?.label,
                frameQuality = FrameQuality.GOOD
            )
            if (guidance.shouldSpeak) {
                _spokenGuidance.tryEmit(guidance.spokenText)
            }
            val endNs = System.nanoTime()
            val latencyMs = (endNs - startNs) / 1_000_000f
            val fps = if (lastFrameTimeNs > 0L && endNs > lastFrameTimeNs) {
                1_000_000_000f / (endNs - lastFrameTimeNs).toFloat()
            } else {
                0f
            }
            lastFrameTimeNs = endNs

            if (nowMs - lastDiagLogMs >= 1000L) {
                lastDiagLogMs = nowMs
                val z = aggregation.zoneDistancesM
                Log.d(
                    TAG,
                    "L1 rot=$rotDeg fps=${String.format("%.1f", fps)} ms=${String.format("%.0f", latencyMs)} hdg=${currentHeading.toInt()} " +
                        "stat=${imuState.isStationary} bypass=$bypassStationaryGate " +
                        "depth=${if (depthEstimator.isRealModel) "REAL" else "FAKE"} " +
                        "L=${fmtDist(z[SpatialZone.LEFT])} C=${fmtDist(z[SpatialZone.CENTER])} R=${fmtDist(z[SpatialZone.RIGHT])} " +
                        "U=${fmtDist(z[SpatialZone.UPPER_HEAD])} D=${fmtDist(z[SpatialZone.LOWER_GROUND])} " +
                        "obj=${detections.firstOrNull()?.let { "${it.label}@${it.zone}" } ?: "none"} " +
                        "steer=${guidance.action} text='${guidance.spokenText}' reason=${outcome.reason}"
                )
            }

            _telemetry.value = NavigationTelemetry(
                isRunning = true,
                fps = fps,
                latencyMs = latencyMs,
                imuState = imuState,
                zoneDistancesM = aggregation.zoneDistancesM,
                activeHazard = dispatched ?: fusedHazards.firstOrNull(),
                audioRoute = proximityRouter.currentRoute.value,
                usingFallbackModel = usingFallbackModel,
                isDepthReal = depthEstimator.isRealModel,
                isObstacleReal = obstacleDetector.isRealModel,
                isAsrReady = _telemetry.value.isAsrReady,
                hapticsSupportsPrimitives = hapticVocabulary.supportsPrimitives,
                calibrationScale = depthEstimator.calibrator.scale,
                suppressionReason = outcome.reason.name,
                bypassStationaryGate = bypassStationaryGate,
                headingDeg = currentHeading,
                guidanceAction = guidance.action,
                guidanceText = guidance.spokenText,
                activeGoalLabel = goal?.label
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Unhandled frame error (recovered without crash)", t)
        }
    }

    private fun initDepthEstimatorSafely(modelFile: File): DepthEstimator {
        val real = LiteRtDepthEstimator(
            modelFile = modelFile,
            calibrator = DepthCalibrator(mode = DepthCalibrationMode.INVERSE_RELATIVE),
            preferCpu = true,
            logger = { Log.i(TAG, it) }
        )
        return try {
            real.initialize()
            // Dry-run shape parity check before swapping into the live hot loop
            val warmup = FloatArray(real.inputSpec.elementCount)
            real.estimate(warmup, 0L)
            real
        } catch (t: Throwable) {
            Log.e(TAG, "Depth model failed init/warmup (${t.message}); using FakeDepthEstimator", t)
            try {
                real.close()
            } catch (_: Throwable) {
            }
            FakeDepthEstimator().apply { initialize() }
        }
    }

    private fun initObstacleDetectorSafely(modelFile: File): ObstacleDetector {
        val real = LiteRtObstacleDetector(
            modelFile = modelFile,
            preferCpu = true,
            logger = { Log.i(TAG, it) }
        )
        return try {
            real.initialize()
            real
        } catch (t: Throwable) {
            Log.e(TAG, "Obstacle model failed init (${t.message}); using FakeObstacleDetector", t)
            try {
                real.close()
            } catch (_: Throwable) {
            }
            FakeObstacleDetector().apply { initialize() }
        }
    }

    private fun copyPlane(plane: ImageProxy.PlaneProxy, reuse: ByteArray): ByteArray {
        val buf = plane.buffer
        buf.rewind()
        val size = buf.remaining()
        val out = if (reuse.size >= size) reuse else ByteArray(size)
        buf.get(out, 0, size)
        return out
    }

    private fun encodeSnapshotJpeg(y: ByteArray, u: ByteArray, v: ByteArray, width: Int, height: Int): ByteArray? {
        return try {
            val nv21 = ByteArray(width * height + (width * height) / 2)
            val yLen = minOf(y.size, width * height)
            System.arraycopy(y, 0, nv21, 0, yLen)
            var offset = width * height
            val uvPairs = minOf(u.size, v.size, (width * height) / 4)
            for (i in 0 until uvPairs) {
                nv21[offset++] = v[i]
                nv21[offset++] = u[i]
            }
            val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
            val rawJpeg = ByteArrayOutputStream().use { baos ->
                yuvImage.compressToJpeg(Rect(0, 0, width, height), 75, baos)
                baos.toByteArray()
            }
            FrameDownscaler.downscaleJpeg(rawJpeg, maxDim = 384, quality = 80)
        } catch (_: Throwable) {
            null
        }
    }

    private fun stopNavigationAndSelf() {
        if (isStarted) {
            isStarted = false
            cameraPipeline.stop()
            imuFusionEngine.stop()
            headingTracker.stop()
            proximityRouter.stop()
            hapticController.cancel()
        }
        _telemetry.value = _telemetry.value.copy(isRunning = false, activeHazard = null, fps = 0f)
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        if (isStarted) {
            cameraPipeline.stop()
            imuFusionEngine.stop()
            headingTracker.stop()
            proximityRouter.stop()
            hapticController.cancel()
            isStarted = false
        }
        modelLoaderExecutor.shutdownNow()
        try {
            depthEstimator.close()
        } catch (_: Throwable) {
        }
        try {
            obstacleDetector.close()
        } catch (_: Throwable) {
        }
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
        _telemetry.value = _telemetry.value.copy(isRunning = false, activeHazard = null, fps = 0f)
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun createNotificationChannel() {
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            AppConfig.FGS_CHANNEL_ID,
            getString(R.string.notification_channel_name),
            NotificationManager.IMPORTANCE_HIGH
        ).apply {
            description = getString(R.string.notification_channel_desc)
            setSound(null, null)
            enableVibration(false)
        }
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, NavigationForegroundService::class.java).apply {
                action = AppConfig.ACTION_STOP_SERVICE
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, AppConfig.FGS_CHANNEL_ID)
            .setContentTitle(getString(R.string.notification_title))
            .setContentText(getString(R.string.notification_text))
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, getString(R.string.action_stop), stopIntent)
            .build()
    }

    private fun resolveVibrator(context: Context): Vibrator {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            manager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }
    }

    companion object {
        private const val TAG = "SixthSense"

        private val _telemetry = MutableStateFlow(NavigationTelemetry())
        val telemetry: StateFlow<NavigationTelemetry> = _telemetry.asStateFlow()

        private val _latestFrameJpeg = MutableStateFlow<ByteArray?>(null)
        val latestFrameJpeg: StateFlow<ByteArray?> = _latestFrameJpeg.asStateFlow()

        private val _spokenGuidance = MutableSharedFlow<String>(extraBufferCapacity = 8)
        val spokenGuidance: SharedFlow<String> = _spokenGuidance.asSharedFlow()

        @Volatile
        var activeGoal: NavigationGoal? = null
            set(value) {
                field = value
                _telemetry.value = _telemetry.value.copy(activeGoalLabel = value?.label)
            }

        @Volatile
        private var activeCalibrator: DepthCalibrator = DepthCalibrator(mode = DepthCalibrationMode.INVERSE_RELATIVE)

        @Volatile
        private var lastLowerZoneMedianRaw: Float = 0.5f

        @Volatile
        var bypassStationaryGate: Boolean = false
            set(value) {
                field = value
                _telemetry.value = _telemetry.value.copy(bypassStationaryGate = value)
            }

        private fun fmtDist(v: Float?): String =
            if (v != null && v.isFinite()) String.format("%.2f", v) else "CLR"

        fun calibrateGroundPlaneFromCurrentTelemetry(defaultDisparity: Float? = null): Float {
            val pitchDeg = _telemetry.value.imuState.pitchDeg.takeIf { kotlin.math.abs(it) >= 5f } ?: -30f
            val disp = defaultDisparity ?: lastLowerZoneMedianRaw
            val updatedScale = activeCalibrator.calibrateFromGroundPlane(
                lowerZoneMedianDisparity = disp,
                pitchDeg = pitchDeg
            )
            _telemetry.value = _telemetry.value.copy(calibrationScale = updatedScale)
            return updatedScale
        }

        fun startService(context: Context) {
            val intent = Intent(context, NavigationForegroundService::class.java)
            context.startForegroundService(intent)
        }

        fun stopService(context: Context) {
            val intent = Intent(context, NavigationForegroundService::class.java).apply {
                action = AppConfig.ACTION_STOP_SERVICE
            }
            context.startService(intent)
        }
    }
}
