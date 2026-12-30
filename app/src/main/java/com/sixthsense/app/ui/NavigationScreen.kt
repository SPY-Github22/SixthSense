package com.sixthsense.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone

private val BgBlack = Color(0xFF000000)
private val SurfaceDark = Color(0xFF141414)
private val AmberPrimary = Color(0xFFFFB300)
private val AmberDim = Color(0xFFCC8F00)
private val HazardRed = Color(0xFFFF5252)
private val SafeGreen = Color(0xFF69F0AE)
private val TextLight = Color(0xFFFFF8E1)

@Composable
fun NavigationScreen(
    state: NavigationUiState,
    onToggleNavigation: () -> Unit,
    onTriggerSceneQuery: () -> Unit,
    onToggleDebugOverlay: () -> Unit,
    onToggleSpeakerAudio: () -> Unit = {},
    onToggleBypassStationaryGate: () -> Unit = {},
    onTriggerHapticTest: (SpatialZone, HazardType) -> Unit = { _, _ -> },
    onCalibrateGroundPlane: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(BgBlack)
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = "SIXTHSENSE",
            color = AmberPrimary,
            fontSize = 28.sp,
            fontWeight = FontWeight.Black,
            letterSpacing = 2.sp,
            modifier = Modifier.semantics {
                contentDescription = "SixthSense Offline Spatial Co-Pilot"
            }
        )

        // Live status announcement panel (TalkBack liveRegion)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(SurfaceDark, RoundedCornerShape(12.dp))
                .border(2.dp, if (state.telemetry.isRunning) AmberPrimary else AmberDim, RoundedCornerShape(12.dp))
                .padding(16.dp)
                .semantics {
                    liveRegion = LiveRegionMode.Polite
                    contentDescription = "Navigation status: ${state.statusAnnouncement}"
                }
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = if (state.telemetry.isRunning) "ACTIVE — OFFLINE" else "STANDBY — OFFLINE",
                    color = if (state.telemetry.isRunning) SafeGreen else AmberPrimary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = state.statusAnnouncement,
                    color = TextLight,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.SemiBold
                )
                if (state.vlmResponseText.isNotBlank()) {
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = state.vlmResponseText,
                        color = AmberPrimary,
                        fontSize = 16.sp
                    )
                }
            }
        }

        // Primary Start / Stop Button (>= 80dp tap target)
        Button(
            onClick = onToggleNavigation,
            colors = ButtonDefaults.buttonColors(
                containerColor = if (state.telemetry.isRunning) HazardRed else AmberPrimary,
                contentColor = BgBlack
            ),
            shape = RoundedCornerShape(14.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 80.dp)
                .testTag("toggle_navigation_button")
                .semantics {
                    contentDescription = if (state.telemetry.isRunning) {
                        "Stop spatial navigation"
                    } else {
                        "Start spatial navigation"
                    }
                }
        ) {
            Text(
                text = if (state.telemetry.isRunning) "STOP NAVIGATION" else "START NAVIGATION",
                fontSize = 22.sp,
                fontWeight = FontWeight.ExtraBold
            )
        }

        // Layer 2 Scene Query Trigger Button (>= 72dp tap target)
        Button(
            onClick = onTriggerSceneQuery,
            colors = ButtonDefaults.buttonColors(
                containerColor = SurfaceDark,
                contentColor = AmberPrimary
            ),
            shape = RoundedCornerShape(14.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 72.dp)
                .border(2.dp, AmberPrimary, RoundedCornerShape(14.dp))
                .testTag("ask_scene_button")
                .semantics {
                    contentDescription = "Ask scene offline using camera and Gemma VLM. Also triggered by Volume Down button."
                }
        ) {
            Text(
                text = "ASK SCENE (VOL DOWN)",
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold
            )
        }

        // Audio Output Toggle (Speaker vs Private Earpiece / Bluetooth)
        OutlinedButton(
            onClick = onToggleSpeakerAudio,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 56.dp)
                .border(1.dp, if (state.speakerAudioEnabled) SafeGreen else AmberDim, RoundedCornerShape(12.dp))
                .testTag("toggle_speaker_button")
                .semantics {
                    contentDescription = if (state.speakerAudioEnabled) {
                        "Audio output set to speaker. Tap to switch to private earpiece."
                    } else {
                        "Audio output set to private earpiece or Bluetooth. Tap to switch to speaker."
                    }
                }
        ) {
            Text(
                text = if (state.speakerAudioEnabled) "AUDIO: SPEAKER ON" else "AUDIO: PRIVATE (EAR / BT)",
                color = if (state.speakerAudioEnabled) SafeGreen else AmberPrimary,
                fontSize = 15.sp,
                fontWeight = FontWeight.Bold
            )
        }

        // Developer Debug Overlay Toggle (>= 64dp tap target)
        OutlinedButton(
            onClick = onToggleDebugOverlay,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 64.dp)
                .border(1.dp, AmberDim, RoundedCornerShape(12.dp))
                .testTag("toggle_debug_button")
                .semantics {
                    contentDescription = if (state.debugOverlayEnabled) {
                        "Hide developer debug telemetry overlay"
                    } else {
                        "Show developer debug telemetry overlay"
                    }
                }
        ) {
            Text(
                text = if (state.debugOverlayEnabled) "DEBUG OVERLAY: ON" else "DEBUG OVERLAY: OFF",
                color = AmberPrimary,
                fontSize = 16.sp,
                fontWeight = FontWeight.Bold
            )
        }

        if (state.debugOverlayEnabled) {
            DebugTelemetryOverlay(
                state = state,
                onToggleBypassStationaryGate = onToggleBypassStationaryGate,
                onTriggerHapticTest = onTriggerHapticTest,
                onCalibrateGroundPlane = onCalibrateGroundPlane
            )
        }
    }
}

@Composable
private fun DebugTelemetryOverlay(
    state: NavigationUiState,
    onToggleBypassStationaryGate: () -> Unit,
    onTriggerHapticTest: (SpatialZone, HazardType) -> Unit,
    onCalibrateGroundPlane: () -> Unit
) {
    val telemetry = state.telemetry
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(SurfaceDark, RoundedCornerShape(12.dp))
            .border(1.dp, AmberPrimary, RoundedCornerShape(12.dp))
            .padding(14.dp)
            .testTag("debug_telemetry_overlay"),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text(
            text = "5-ZONE DEPTH TELEMETRY",
            color = AmberPrimary,
            fontSize = 14.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )

        ZoneCell(SpatialZone.UPPER_HEAD, telemetry.zoneDistancesM[SpatialZone.UPPER_HEAD])
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            ZoneCell(SpatialZone.LEFT, telemetry.zoneDistancesM[SpatialZone.LEFT], Modifier.weight(1f))
            ZoneCell(SpatialZone.CENTER, telemetry.zoneDistancesM[SpatialZone.CENTER], Modifier.weight(1f))
            ZoneCell(SpatialZone.RIGHT, telemetry.zoneDistancesM[SpatialZone.RIGHT], Modifier.weight(1f))
        }
        ZoneCell(SpatialZone.LOWER_GROUND, telemetry.zoneDistancesM[SpatialZone.LOWER_GROUND])

        // Runtime Status Strip
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(BgBlack, RoundedCornerShape(8.dp))
                .border(1.dp, AmberDim, RoundedCornerShape(8.dp))
                .padding(10.dp)
                .testTag("runtime_status_strip"),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            val depthStatus = if (telemetry.isDepthReal) "REAL" else "FAKE"
            val obstacleStatus = if (telemetry.isObstacleReal) "REAL" else "FAKE"
            val asrStatus = if (telemetry.isAsrReady) "READY" else "FALLBACK"
            val hapticsMode = if (telemetry.hapticsSupportsPrimitives) {
                "Haptics: API31 Primitives"
            } else {
                "Haptics: Waveform Fallback"
            }
            Text(
                text = "Depth: $depthStatus | Obstacle: $obstacleStatus",
                color = TextLight,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = "VLM: ${state.vlmState.name} | ASR: $asrStatus",
                color = AmberPrimary,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = "Audio: ${telemetry.audioRoute.name} | $hapticsMode",
                color = TextLight,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = "FPS: ${String.format("%.1f", telemetry.fps)} | Latency: ${String.format("%.1f", telemetry.latencyMs)} ms | Pitch: ${String.format("%.1f", telemetry.imuState.pitchDeg)}°",
                color = TextLight,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = if (telemetry.imuState.isStationary) {
                    "Motion: STATIONARY | Cal Scale: ${String.format("%.2f", telemetry.calibrationScale)}"
                } else {
                    "Motion: WALKING | Cal Scale: ${String.format("%.2f", telemetry.calibrationScale)}"
                },
                color = AmberDim,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = "Suppression: ${telemetry.suppressionReason} | BypassStat: ${if (telemetry.bypassStationaryGate) "ON" else "OFF"}",
                color = AmberPrimary,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = "Heading: ${telemetry.headingDeg.toInt()}° | Action: ${telemetry.guidanceAction.name}",
                color = TextLight,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
            if (!telemetry.activeGoalLabel.isNullOrBlank()) {
                Text(
                    text = "Goal: ${telemetry.activeGoalLabel}",
                    color = SafeGreen,
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }

        // Bypass Stationary Gate Toggle (desk testing)
        OutlinedButton(
            onClick = onToggleBypassStationaryGate,
            shape = RoundedCornerShape(8.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .border(1.dp, if (telemetry.bypassStationaryGate) SafeGreen else AmberDim, RoundedCornerShape(8.dp))
                .testTag("bypass_stationary_button")
                .semantics {
                    contentDescription = if (telemetry.bypassStationaryGate) {
                        "Disable bypass stationary gate"
                    } else {
                        "Bypass stationary gate for desk haptic testing"
                    }
                }
        ) {
            Text(
                text = if (telemetry.bypassStationaryGate) "BYPASS STATIONARY GATE: ON" else "BYPASS STATIONARY GATE: OFF",
                color = if (telemetry.bypassStationaryGate) SafeGreen else AmberPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace
            )
        }

        // Haptic Signature Tester
        Text(
            text = "HAPTIC SIGNATURE TESTER",
            color = AmberPrimary,
            fontSize = 13.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            HapticTestButton("DROP_OFF", "Test drop-off haptic alert", "haptic_test_drop_off", Modifier.weight(1f)) {
                onTriggerHapticTest(SpatialZone.LOWER_GROUND, HazardType.DROP_OFF)
            }
            HapticTestButton("HEAD_HEIGHT", "Test head-height haptic alert", "haptic_test_head_height", Modifier.weight(1f)) {
                onTriggerHapticTest(SpatialZone.UPPER_HEAD, HazardType.HEAD_HEIGHT)
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            HapticTestButton("LEFT", "Test left obstacle haptic pulse", "haptic_test_left", Modifier.weight(1f)) {
                onTriggerHapticTest(SpatialZone.LEFT, HazardType.OBSTACLE)
            }
            HapticTestButton("CENTER", "Test center obstacle haptic pulse", "haptic_test_center", Modifier.weight(1f)) {
                onTriggerHapticTest(SpatialZone.CENTER, HazardType.OBSTACLE)
            }
            HapticTestButton("RIGHT", "Test right obstacle haptic pulse", "haptic_test_right", Modifier.weight(1f)) {
                onTriggerHapticTest(SpatialZone.RIGHT, HazardType.OBSTACLE)
            }
        }

        // 1-Tap Ground Calibration Button
        Button(
            onClick = onCalibrateGroundPlane,
            colors = ButtonDefaults.buttonColors(containerColor = AmberPrimary, contentColor = BgBlack),
            shape = RoundedCornerShape(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 52.dp)
                .testTag("calibrate_ground_button")
                .semantics {
                    contentDescription = "Calibrate ground plane depth scale using current IMU pitch"
                }
        ) {
            Text(
                text = "CALIBRATE GROUND PLANE",
                fontSize = 14.sp,
                fontWeight = FontWeight.ExtraBold
            )
        }
    }
}

@Composable
private fun HapticTestButton(
    label: String,
    a11yDescription: String,
    tag: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    OutlinedButton(
        onClick = onClick,
        shape = RoundedCornerShape(8.dp),
        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp),
        modifier = modifier
            .heightIn(min = 48.dp)
            .border(1.dp, AmberDim, RoundedCornerShape(8.dp))
            .testTag(tag)
            .semantics {
                contentDescription = a11yDescription
            }
    ) {
        Text(
            text = label,
            color = AmberPrimary,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            textAlign = TextAlign.Center
        )
    }
}

@Composable
private fun ZoneCell(
    zone: SpatialZone,
    distanceM: Float?,
    modifier: Modifier = Modifier
) {
    val valid = distanceM != null && distanceM.isFinite()
    val color = when {
        !valid -> Color(0xFF1F2A1F)
        distanceM < 1.2f -> Color(0xFF661818)
        distanceM <= 2.5f -> Color(0xFF664800)
        else -> Color(0xFF183D28)
    }
    val label = if (valid) String.format("%.2fm", distanceM) else "CLR"

    Box(
        modifier = modifier
            .fillMaxWidth()
            .background(color, RoundedCornerShape(8.dp))
            .border(1.dp, AmberDim, RoundedCornerShape(8.dp))
            .padding(vertical = 8.dp, horizontal = 6.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = "${zone.name}\n$label",
            color = TextLight,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            textAlign = TextAlign.Center
        )
    }
}
