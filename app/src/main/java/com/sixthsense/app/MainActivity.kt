package com.sixthsense.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.KeyEvent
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
import com.sixthsense.app.ui.NavigationScreen
import com.sixthsense.app.ui.NavigationViewModel

class MainActivity : ComponentActivity() {

    private val viewModel: NavigationViewModel by viewModels()

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { /* Permissions granted/denied state handled gracefully at service start */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestMissingPermissions()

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
                    onToggleNavigation = { viewModel.toggleNavigation() },
                    onTriggerSceneQuery = { viewModel.triggerSceneQuery() },
                    onToggleDebugOverlay = { viewModel.toggleDebugOverlay() },
                    onTriggerHapticTest = { zone, type -> viewModel.triggerHapticTest(zone, type) },
                    onCalibrateGroundPlane = { viewModel.triggerGroundCalibration() }
                )
            }
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN &&
            (event?.repeatCount ?: 0) == 0 &&
            viewModel.uiState.value.telemetry.isRunning
        ) {
            viewModel.triggerSceneQuery()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    private fun requestMissingPermissions() {
        val needed = buildList {
            add(Manifest.permission.CAMERA)
            add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }

        if (needed.isNotEmpty()) {
            permissionLauncher.launch(needed.toTypedArray())
        }
    }
}
