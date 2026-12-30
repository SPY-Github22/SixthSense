package com.sixthsense.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.KeyEvent
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.getValue
import androidx.compose.ui.graphics.Color
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.sixthsense.app.guidance.CompassGeoMath
import com.sixthsense.app.ui.NavigationScreen
import com.sixthsense.app.ui.NavigationViewModel

class MainActivity : ComponentActivity() {

    private val viewModel: NavigationViewModel by viewModels()
    private var pendingStartNavigationAfterGrant = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val denied = results.filterValues { !it }.keys
        if (denied.isEmpty()) {
            if (pendingStartNavigationAfterGrant) {
                pendingStartNavigationAfterGrant = false
                viewModel.toggleNavigation()
            }
        } else {
            pendingStartNavigationAfterGrant = false
            val names = denied.joinToString(", ") { it.substringAfterLast('.') }
            Log.e("SixthSense", "Runtime permissions denied: $names")
            viewModel.reportPermissionDenied(names)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestMissingPermissions()
        handleGeoIntent(intent)

        val colorScheme = darkColorScheme(
            primary = Color(0xFFFFB300),
            onPrimary = Color.Black,
            background = Color.Black,
            surface = Color(0xFF141414),
            onSurface = Color(0xFFFFF8E1)
        )

        setContent {
            MaterialTheme(colorScheme = colorScheme) {
                val state by viewModel.uiState.collectAsStateWithLifecycle()
                NavigationScreen(
                    state = state,
                    onToggleNavigation = { handleToggleNavigationWithPermissions() },
                    onTriggerSceneQuery = {
                        Log.d("SixthSense", "Ask Scene button tapped")
                        viewModel.triggerSceneQuery()
                    },
                    onToggleDebugOverlay = {
                        Log.d("SixthSense", "Debug Overlay toggled")
                        viewModel.toggleDebugOverlay()
                    },
                    onToggleSpeakerAudio = {
                        Log.d("SixthSense", "Speaker Audio toggled")
                        viewModel.toggleSpeakerAudio()
                    },
                    onToggleBypassStationaryGate = {
                        Log.d("SixthSense", "Bypass Stationary Gate toggled")
                        viewModel.toggleBypassStationaryGate()
                    },
                    onTriggerHapticTest = { zone, type ->
                        Log.d("SixthSense", "Haptic self-test tapped: $type $zone")
                        viewModel.triggerHapticTest(zone, type)
                    },
                    onCalibrateGroundPlane = {
                        Log.d("SixthSense", "Ground plane calibration tapped")
                        viewModel.triggerGroundCalibration()
                    }
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleGeoIntent(intent)
    }

    private fun handleGeoIntent(intent: Intent?) {
        val data = intent?.dataString ?: return
        val goal = CompassGeoMath.parseGeoUri(data) ?: return
        Log.i("SixthSense", "Received offline geo goal: ${goal.label}")
        viewModel.setNavigationGoal(goal)
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN && (event?.repeatCount ?: 0) == 0) {
            viewModel.triggerSceneQuery()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    private fun handleToggleNavigationWithPermissions() {
        Log.d("SixthSense", "Start/Stop Navigation tapped (running=${viewModel.uiState.value.telemetry.isRunning})")
        if (viewModel.uiState.value.telemetry.isRunning) {
            viewModel.toggleNavigation()
            return
        }
        val missing = missingPermissions()
        if (missing.isEmpty()) {
            viewModel.toggleNavigation()
        } else {
            pendingStartNavigationAfterGrant = true
            permissionLauncher.launch(missing.toTypedArray())
        }
    }

    private fun missingPermissions(): List<String> = buildList {
        add(Manifest.permission.CAMERA)
        add(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            add(Manifest.permission.POST_NOTIFICATIONS)
        }
    }.filter {
        ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
    }

    private fun requestMissingPermissions() {
        val needed = missingPermissions()
        if (needed.isNotEmpty()) {
            permissionLauncher.launch(needed.toTypedArray())
        }
    }
}
