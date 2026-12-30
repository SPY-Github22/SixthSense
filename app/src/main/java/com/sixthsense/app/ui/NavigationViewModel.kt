package com.sixthsense.app.ui

import android.app.Application
import android.content.Context
import android.os.Build
import android.os.Vibrator
import android.os.VibratorManager
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.sixthsense.app.audio.OfflineTtsEngine
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.haptics.HapticVocabulary
import com.sixthsense.app.reasoning.LiteRtLmManager
import com.sixthsense.app.reasoning.SceneQueryUseCase
import com.sixthsense.app.reasoning.SherpaOnnxLoader
import com.sixthsense.app.reasoning.VlmState
import com.sixthsense.app.service.NavigationForegroundService
import com.sixthsense.app.service.NavigationTelemetry
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

data class NavigationUiState(
    val telemetry: NavigationTelemetry = NavigationTelemetry(),
    val vlmState: VlmState = VlmState.UNLOADED,
    val vlmResponseText: String = "",
    val statusAnnouncement: String = "SixthSense ready. Tap Start Navigation.",
    val debugOverlayEnabled: Boolean = false
)

/**
 * Connects foreground service telemetry, on-demand Layer 2 VLM stream, private TTS,
 * and hardware self-test controls inside the Developer Debug Overlay.
 * CRITICAL: Dispatches LiteRtLmManager.shutdown() OFF viewModelScope in onCleared().
 */
class NavigationViewModel(
    application: Application
) : AndroidViewModel(application) {

    private val modelsDir = File(application.filesDir, AppConfig.MODELS_DIR_NAME)
    private val modelFile = File(modelsDir, AppConfig.VLM_MODEL_FILENAME)
    private val asrDir = File(modelsDir, "asr")

    private val vibrator: Vibrator = resolveVibrator(application)
    private val hapticVocabulary = HapticVocabulary(vibrator)

    private val liteRtLmManager = LiteRtLmManager(modelFile = modelFile)
    private val sceneQueryUseCase = SceneQueryUseCase(
        lmManager = liteRtLmManager,
        latestFrameJpegProvider = { NavigationForegroundService.latestFrameJpeg.value }
    )
    private val ttsEngine = OfflineTtsEngine(application)

    private val _uiState = MutableStateFlow(
        NavigationUiState(
            telemetry = NavigationTelemetry(
                hapticsSupportsPrimitives = hapticVocabulary.supportsPrimitives,
                isAsrReady = SherpaOnnxLoader.isAarPresent() && SherpaOnnxLoader.hasAsrModels(asrDir)
            )
        )
    )
    val uiState: StateFlow<NavigationUiState> = _uiState.asStateFlow()

    private var activeQueryJob: Job? = null

    init {
        viewModelScope.launch {
            NavigationForegroundService.telemetry.collect { telemetry ->
                _uiState.update { state ->
                    val announcement = when {
                        !telemetry.isRunning -> "Navigation stopped."
                        telemetry.activeHazard != null ->
                            "${telemetry.activeHazard.type.name} ${telemetry.activeHazard.zone.name} " +
                                String.format("%.1f meters", telemetry.activeHazard.distanceM)
                        telemetry.imuState.isStationary -> "Stationary. Low-power monitoring active."
                        else -> "Path clear. Monitoring ahead."
                    }
                    state.copy(
                        telemetry = telemetry.copy(
                            hapticsSupportsPrimitives = hapticVocabulary.supportsPrimitives
                        ),
                        statusAnnouncement = announcement
                    )
                }
            }
        }
        viewModelScope.launch {
            liteRtLmManager.state.collect { vlmState ->
                _uiState.update { it.copy(vlmState = vlmState) }
            }
        }
    }

    fun toggleNavigation() {
        val context = getApplication<Application>()
        if (_uiState.value.telemetry.isRunning) {
            sceneQueryUseCase.cancel()
            ttsEngine.stop()
            NavigationForegroundService.stopService(context)
        } else {
            NavigationForegroundService.startService(context)
        }
    }

    fun toggleDebugOverlay() {
        _uiState.update { it.copy(debugOverlayEnabled = !it.debugOverlayEnabled) }
    }

    fun triggerHapticTest(zone: SpatialZone, type: HazardType) {
        val event = HazardEvent(
            zone = zone,
            type = type,
            distanceM = 1.0f,
            confidence = 1.0f,
            timestampNs = System.nanoTime()
        )
        val pattern = hapticVocabulary.buildPattern(event) ?: return
        vibrator.vibrate(pattern.effect)
        _uiState.update {
            it.copy(statusAnnouncement = "Haptic test fired: ${type.name} ${zone.name}")
        }
    }

    fun triggerGroundCalibration() {
        val newScale = NavigationForegroundService.calibrateGroundPlaneFromCurrentTelemetry()
        _uiState.update {
            it.copy(
                telemetry = it.telemetry.copy(calibrationScale = newScale),
                statusAnnouncement = String.format("Ground calibrated. Scale %.2f", newScale)
            )
        }
    }

    fun triggerSceneQuery(explicitPrompt: String? = null) {
        activeQueryJob?.cancel()
        ttsEngine.stop()
        _uiState.update { it.copy(vlmResponseText = "", statusAnnouncement = "Analyzing scene offline...") }

        activeQueryJob = viewModelScope.launch {
            val builder = StringBuilder()
            try {
                val tokenFlow = sceneQueryUseCase.query(explicitPrompt = explicitPrompt, captureVoiceQuery = explicitPrompt == null)
                ttsEngine.speakStream(
                    tokens = tokenFlow,
                    routeProvider = { _uiState.value.telemetry.audioRoute },
                    onSentenceSpoken = { sentence ->
                        if (builder.isNotEmpty()) builder.append(' ')
                        builder.append(sentence)
                        _uiState.update {
                            it.copy(
                                vlmResponseText = builder.toString(),
                                statusAnnouncement = sentence
                            )
                        }
                    }
                )
            } catch (t: Throwable) {
                val message = when (liteRtLmManager.state.value) {
                    VlmState.MODEL_MISSING -> "Gemma VLM model missing from device storage."
                    else -> t.message ?: "Scene analysis unavailable."
                }
                _uiState.update {
                    it.copy(
                        vlmResponseText = message,
                        statusAnnouncement = message
                    )
                }
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        activeQueryJob?.cancel()
        ttsEngine.shutdown()
        // Never run LiteRT-LM cleanup inside viewModelScope — shutdown executes on LiteRtLmThread.
        liteRtLmManager.shutdown(awaitCompletion = false)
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
}
