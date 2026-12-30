package com.sixthsense.app.ui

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
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.reasoning.VlmState
import com.sixthsense.app.service.NavigationTelemetry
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
    fun togglingDebugModeDisplaysFiveZoneTelemetryHud() {
        var debugOn = false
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
            )
        )

        val stateHolder = androidx.compose.runtime.mutableStateOf(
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
                }
            )
        }

        composeTestRule.onNodeWithTag("debug_telemetry_overlay").assertDoesNotExist()
        composeTestRule.onNodeWithTag("toggle_debug_button").performClick()
        composeTestRule.onNodeWithTag("debug_telemetry_overlay").performScrollTo().assertIsDisplayed()
        composeTestRule.onNodeWithText("5-ZONE DEPTH TELEMETRY").assertIsDisplayed()
        composeTestRule.onNodeWithText("UPPER_HEAD", substring = true).assertIsDisplayed()
        composeTestRule.onNodeWithText("LOWER_GROUND", substring = true).assertIsDisplayed()
        composeTestRule.onNodeWithText("VLM: READY", substring = true).assertIsDisplayed()
    }
}
