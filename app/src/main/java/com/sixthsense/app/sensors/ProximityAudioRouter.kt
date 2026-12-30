package com.sixthsense.app.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import com.sixthsense.app.core.config.AppConfig
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.min

enum class AudioRoute {
    /** Private audio routed to connected open-ear Bluetooth / bone-conduction headset. */
    BLUETOOTH_OPEN_EAR,

    /** Private audio routed to earpiece speaker when held near the ear. */
    EARPIECE,

    /** Loud speaker output suppressed to prevent public broadcasting & traffic masking. */
    HELD_PRIVATE
}

interface AudioRoutingBackend {
    fun isBluetoothOpenEarConnected(): Boolean
    fun routeToEarpiece()
    fun routeToBluetooth()
    fun setModeNormalAndClear()
}

class AndroidAudioRoutingBackend(
    private val audioManager: AudioManager
) : AudioRoutingBackend {

    @Suppress("DEPRECATION")
    override fun isBluetoothOpenEarConnected(): Boolean {
        val devices = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        return devices.any {
            it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && it.type == AudioDeviceInfo.TYPE_BLE_HEADSET)
        }
    }

    @Suppress("DEPRECATION")
    override fun routeToEarpiece() {
        audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val earpiece = audioManager.availableCommunicationDevices
                .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE }
            if (earpiece != null) {
                audioManager.setCommunicationDevice(earpiece)
            }
        } else {
            audioManager.isSpeakerphoneOn = false
        }
    }

    @Suppress("DEPRECATION")
    override fun routeToBluetooth() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val bt = audioManager.availableCommunicationDevices.firstOrNull {
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                    it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
            }
            if (bt != null) {
                audioManager.setCommunicationDevice(bt)
            } else {
                audioManager.clearCommunicationDevice()
            }
        } else {
            audioManager.isSpeakerphoneOn = false
        }
    }

    @Suppress("DEPRECATION")
    override fun setModeNormalAndClear() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            audioManager.clearCommunicationDevice()
        } else {
            audioManager.isSpeakerphoneOn = false
        }
        audioManager.mode = AudioManager.MODE_NORMAL
    }
}

/**
 * Proximity-sensor-driven private audio router.
 * - Open-ear Bluetooth connected -> BLUETOOTH_OPEN_EAR regardless of proximity.
 * - Proximity NEAR (< min(2.5cm, maxRange)) -> MODE_IN_COMMUNICATION + EARPIECE.
 * - Proximity FAR (no BT) -> HELD_PRIVATE (suppress loudspeaker broadcast).
 */
class ProximityAudioRouter(
    private val backend: AudioRoutingBackend,
    private val sensorManager: SensorManager? = null,
    private val onRaiseToEarCue: () -> Unit = {}
) : SensorEventListener {

    private val proximitySensor: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_PROXIMITY)
    private var sensorMaxRangeCm: Float = proximitySensor?.maximumRange ?: DEFAULT_MAX_RANGE_CM

    private val _currentRoute = MutableStateFlow(AudioRoute.HELD_PRIVATE)
    val currentRoute: StateFlow<AudioRoute> = _currentRoute.asStateFlow()

    private var isRunning = false

    fun start() {
        if (isRunning) return
        isRunning = true
        proximitySensor?.let {
            sensorMaxRangeCm = it.maximumRange
            sensorManager?.registerListener(this, it, SensorManager.SENSOR_DELAY_NORMAL)
        }
        evaluateProximity(distanceCm = sensorMaxRangeCm, maxRangeCm = sensorMaxRangeCm)
    }

    fun evaluateProximity(distanceCm: Float, maxRangeCm: Float = sensorMaxRangeCm): AudioRoute {
        val route = when {
            backend.isBluetoothOpenEarConnected() -> {
                backend.routeToBluetooth()
                AudioRoute.BLUETOOTH_OPEN_EAR
            }

            distanceCm < min(AppConfig.PROXIMITY_NEAR_THRESHOLD_CM, maxRangeCm) -> {
                backend.routeToEarpiece()
                AudioRoute.EARPIECE
            }

            else -> {
                if (_currentRoute.value == AudioRoute.EARPIECE) {
                    backend.setModeNormalAndClear()
                }
                onRaiseToEarCue()
                AudioRoute.HELD_PRIVATE
            }
        }
        _currentRoute.value = route
        return route
    }

    fun stop() {
        if (isRunning) {
            sensorManager?.unregisterListener(this)
            isRunning = false
        }
        backend.setModeNormalAndClear()
        _currentRoute.value = AudioRoute.HELD_PRIVATE
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type == Sensor.TYPE_PROXIMITY && event.values.isNotEmpty()) {
            evaluateProximity(distanceCm = event.values[0], maxRangeCm = event.sensor.maximumRange)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        private const val DEFAULT_MAX_RANGE_CM = 5.0f

        fun create(context: Context, onRaiseToEarCue: () -> Unit = {}): ProximityAudioRouter {
            val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
            val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            return ProximityAudioRouter(
                backend = AndroidAudioRoutingBackend(audioManager),
                sensorManager = sensorManager,
                onRaiseToEarCue = onRaiseToEarCue
            )
        }
    }
}
