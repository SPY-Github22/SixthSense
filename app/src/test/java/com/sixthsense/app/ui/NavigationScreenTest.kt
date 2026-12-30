package com.sixthsense.app.ui

import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.reasoning.VlmState
import com.sixthsense.app.service.NavigationTelemetry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.annotation.Config

@RunWith(AndroidJUnit4::class)
@Config(sdk = [34], qualifiers = "w412dp-h915dp-xhdpi")
class NavigationScreenTest {

    @get:Rule
    val composeTestRule = createComposeRule()

    @Test
    fun primaryControlsHaveContentDescriptionsAndMinimumTouchTargets() {
        composeTestRule.setContent {
            NavigationScreen(
                state = NavigationUiState(),
                onToggleNavigation = {},
                onTriggerSceneQuery = {},
                onToggleDebugOverlay = {}
            )
        }

        val tags = listOf("toggle_navigation_button", "ask_scene_button", "toggle_debug_button")
        for (tag in tags) {
            val node = composeTestRule.onNodeWithTag(tag)
            node.assertIsDisplayed()
            node.assertHeightIsAtLeast(64.dp)
            val descriptions = node.fetchSemanticsNode().config
                .getOrElse(SemanticsProperties.ContentDescription) { emptyList() }
            assertTrue(
                "Control $tag must have non-empty contentDescription",
                descriptions.any { it.isNotBlank() }
            )
        }
    }

    @Test
    fun togglingDebugModeRevealsSelfTestPanelStatusStripAndInvokesCallbacks() {
        var debugOn = false
        var lastHaptic: Pair<SpatialZone, HazardType>? = null
        var calibrateCount = 0

        val telemetry = NavigationTelemetry(
            isRunning = true,
            fps = 17.5f,
            latencyMs = 24.3f,
            imuState = ImuState(pitchDeg = -18.5f, isStationary = false),
            zoneDistancesM = mapOf(
                SpatialZone.UPPER_HEAD to 3.2f,
                SpatialZone.LEFT to 1.8f,
                SpatialZone.CENTER to 0.9f,
                SpatialZone.RIGHT to 2.4f,
                SpatialZone.LOWER_GROUND to 1.6f
            ),
            isDepthReal = false,
            isObstacleReal = false,
            isAsrReady = false,
            hapticsSupportsPrimitives = true
        )

        val stateHolder = mutableStateOf(
            NavigationUiState(telemetry = telemetry, vlmState = VlmState.READY, debugOverlayEnabled = false)
        )

        composeTestRule.setContent {
            NavigationScreen(
                state = stateHolder.value,
                onToggleNavigation = {},
                onTriggerSceneQuery = {},
                onToggleDebugOverlay = {
                    debugOn = !debugOn
                    stateHolder.value = stateHolder.value.copy(debugOverlayEnabled = debugOn)
                },
                onTriggerHapticTest = { zone, type -> lastHaptic = zone to type },
                onCalibrateGroundPlane = { calibrateCount++ }
            )
        }

        composeTestRule.onNodeWithTag("debug_telemetry_overlay").assertDoesNotExist()
        composeTestRule.onNodeWithTag("toggle_debug_button").performClick()

        composeTestRule.onNodeWithTag("debug_telemetry_overlay").performScrollTo().assertIsDisplayed()
        composeTestRule.onNodeWithTag("runtime_status_strip").performScrollTo().assertIsDisplayed()
        composeTestRule.onNodeWithText("Depth: FAKE | Obstacle: FAKE").assertIsDisplayed()
        composeTestRule.onNodeWithText("VLM: READY | ASR: FALLBACK").assertIsDisplayed()
        composeTestRule.onNodeWithText("Haptics: API31 Primitives", substring = true).assertIsDisplayed()

        // Verify all 5 Haptic Signature Tester buttons + Ground Calibration meet >= 48dp & TalkBack requirements
        val debugTags = listOf(
            "haptic_test_drop_off",
            "haptic_test_head_height",
            "haptic_test_left",
            "haptic_test_center",
            "haptic_test_right",
            "calibrate_ground_button"
        )
        for (tag in debugTags) {
            val node = composeTestRule.onNodeWithTag(tag)
            node.performScrollTo().assertIsDisplayed()
            node.assertHeightIsAtLeast(48.dp)
            val descriptions = node.fetchSemanticsNode().config
                .getOrElse(SemanticsProperties.ContentDescription) { emptyList() }
            assertTrue(
                "Control $tag must have non-empty contentDescription",
                descriptions.any { it.isNotBlank() }
            )
        }

        composeTestRule.onNodeWithTag("haptic_test_drop_off").performScrollTo().performClick()
        assertEquals(SpatialZone.LOWER_GROUND to HazardType.DROP_OFF, lastHaptic)

        composeTestRule.onNodeWithTag("haptic_test_right").performScrollTo().performClick()
        assertEquals(SpatialZone.RIGHT to HazardType.OBSTACLE, lastHaptic)

        composeTestRule.onNodeWithTag("calibrate_ground_button").performScrollTo().performClick()
        assertEquals(1, calibrateCount)
    }
}
