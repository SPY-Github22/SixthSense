package com.sixthsense.app.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.ImuState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Android 50 Hz IMU fusion engine wrapping [ImuFilterCore].
 * Registers TYPE_ACCELEROMETER and TYPE_GYROSCOPE at 20 ms sampling period.
 */
class ImuFusionEngine(
    context: Context,
    private val filterCore: ImuFilterCore = ImuFilterCore()
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val accelerometer: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyroscope: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

    private val _imuState = MutableStateFlow(ImuState())
    val imuState: StateFlow<ImuState> = _imuState.asStateFlow()

    private val latestAccel = FloatArray(3)
    private val latestGyro = FloatArray(3)
    private var hasAccelSample = false
    private var isRunning = false

    fun start() {
        if (isRunning || sensorManager == null) return
        filterCore.reset()
        hasAccelSample = false
        accelerometer?.let {
            sensorManager.registerListener(this, it, AppConfig.IMU_SAMPLING_PERIOD_US)
        }
        gyroscope?.let {
            sensorManager.registerListener(this, it, AppConfig.IMU_SAMPLING_PERIOD_US)
        }
        isRunning = true
    }

    fun stop() {
        if (!isRunning) return
        sensorManager?.unregisterListener(this)
        isRunning = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                latestAccel[0] = event.values[0]
                latestAccel[1] = event.values[1]
                latestAccel[2] = event.values[2]
                hasAccelSample = true
                _imuState.value = filterCore.update(
                    ax = latestAccel[0],
                    ay = latestAccel[1],
                    az = latestAccel[2],
                    gx = latestGyro[0],
                    gy = latestGyro[1],
                    gz = latestGyro[2],
                    timestampNs = event.timestamp
                )
            }

            Sensor.TYPE_GYROSCOPE -> {
                latestGyro[0] = event.values[0]
                latestGyro[1] = event.values[1]
                latestGyro[2] = event.values[2]
                if (hasAccelSample) {
                    _imuState.value = filterCore.update(
                        ax = latestAccel[0],
                        ay = latestAccel[1],
                        az = latestAccel[2],
                        gx = latestGyro[0],
                        gy = latestGyro[1],
                        gz = latestGyro[2],
                        timestampNs = event.timestamp
                    )
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
