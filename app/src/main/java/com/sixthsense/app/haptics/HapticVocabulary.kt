package com.sixthsense.app.haptics

import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import androidx.annotation.RequiresApi
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.SpatialZone

data class HapticPattern(
    val effect: VibrationEffect,
    val usedPrimitives: Boolean,
    val scale: Float,
    val cadenceGapMs: Long,
    val pulseCount: Int
)

/**
 * Translates spatial hazards into distinct, noise-proof palm haptic signatures.
 * Probes primitive support on API 31+ and falls back deterministically to createWaveform.
 */
class HapticVocabulary(
    private val vibrator: Vibrator,
    private val sdkIntProvider: () -> Int = { Build.VERSION.SDK_INT }
) {
    val supportsPrimitives: Boolean by lazy {
        probePrimitiveSupport()
    }

    private fun probePrimitiveSupport(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || sdkIntProvider() < Build.VERSION_CODES.S) {
            return false
        }
        return try {
            probePrimitivesApi31()
        } catch (_: Throwable) {
            false
        }
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun probePrimitivesApi31(): Boolean = vibrator.areAllPrimitivesSupported(
        VibrationEffect.Composition.PRIMITIVE_LOW_TICK,
        VibrationEffect.Composition.PRIMITIVE_THUD,
        VibrationEffect.Composition.PRIMITIVE_CLICK
    )

    fun computeScale(distanceM: Float): Float {
        if (!distanceM.isFinite()) return AppConfig.HAPTIC_MIN_SCALE
        return (1f - distanceM / AppConfig.MAX_ENVELOPE_METERS)
            .coerceIn(AppConfig.HAPTIC_MIN_SCALE, AppConfig.HAPTIC_MAX_SCALE)
    }

    fun computeCadenceGapMs(distanceM: Float): Long {
        if (!distanceM.isFinite()) return MAX_OBSTACLE_GAP_MS
        val normalized = (distanceM / AppConfig.MAX_ENVELOPE_METERS).coerceIn(0f, 1f)
        return (MIN_OBSTACLE_GAP_MS + normalized * (MAX_OBSTACLE_GAP_MS - MIN_OBSTACLE_GAP_MS)).toLong()
    }

    fun buildPattern(event: HazardEvent): HapticPattern? {
        if (!event.distanceM.isFinite() || event.distanceM > AppConfig.MAX_ENVELOPE_METERS) {
            return null
        }

        val usePrimitives = supportsPrimitives
        return when (event.type) {
            HazardType.DROP_OFF -> buildDropOffPattern(usePrimitives)
            HazardType.HEAD_HEIGHT -> buildHeadHeightPattern(usePrimitives)
            HazardType.OBSTACLE -> buildObstaclePattern(event.zone, event.distanceM, usePrimitives)
        }
    }

    private fun buildDropOffPattern(usePrimitives: Boolean): HapticPattern {
        val primitiveActive = usePrimitives &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            sdkIntProvider() >= Build.VERSION_CODES.S
        val effect = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && primitiveActive) {
            composeDropOffApi31()
        } else {
            VibrationEffect.createWaveform(
                longArrayOf(0L, 120L, 40L, 120L),
                intArrayOf(0, 255, 0, 255),
                -1
            )
        }
        return HapticPattern(
            effect = effect,
            usedPrimitives = primitiveActive,
            scale = 1.0f,
            cadenceGapMs = 40L,
            pulseCount = if (primitiveActive) 1 else 2
        )
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun composeDropOffApi31(): VibrationEffect =
        VibrationEffect.startComposition()
            .addPrimitive(VibrationEffect.Composition.PRIMITIVE_THUD, 1.0f, 0)
            .compose()

    private fun buildHeadHeightPattern(usePrimitives: Boolean): HapticPattern {
        val primitiveActive = usePrimitives &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            sdkIntProvider() >= Build.VERSION_CODES.S
        val effect = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && primitiveActive) {
            composeHeadHeightApi31()
        } else {
            VibrationEffect.createWaveform(
                longArrayOf(0L, 45L, 50L, 45L),
                intArrayOf(0, 240, 0, 240),
                -1
            )
        }
        return HapticPattern(
            effect = effect,
            usedPrimitives = primitiveActive,
            scale = 1.0f,
            cadenceGapMs = 60L,
            pulseCount = 2
        )
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun composeHeadHeightApi31(): VibrationEffect =
        VibrationEffect.startComposition()
            .addPrimitive(VibrationEffect.Composition.PRIMITIVE_CLICK, 1.0f, 0)
            .addPrimitive(VibrationEffect.Composition.PRIMITIVE_CLICK, 1.0f, 60)
            .compose()

    private fun buildObstaclePattern(
        zone: SpatialZone,
        distanceM: Float,
        usePrimitives: Boolean
    ): HapticPattern {
        val pulseCount = when (zone) {
            SpatialZone.LEFT -> 1
            SpatialZone.CENTER -> 2
            SpatialZone.RIGHT -> 3
            SpatialZone.UPPER_HEAD -> 2
            SpatialZone.LOWER_GROUND -> 1
        }
        val scale = computeScale(distanceM)
        val gapMs = computeCadenceGapMs(distanceM)
        val amplitude = (scale * 255f).toInt().coerceIn(89, 255)

        val primitiveActive = usePrimitives &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            sdkIntProvider() >= Build.VERSION_CODES.S
        val effect = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && primitiveActive) {
            composeObstacleApi31(pulseCount, scale, gapMs)
        } else {
            val timings = LongArray(pulseCount * 2)
            val amplitudes = IntArray(pulseCount * 2)
            for (i in 0 until pulseCount) {
                timings[i * 2] = if (i == 0) 0L else gapMs
                amplitudes[i * 2] = 0
                timings[i * 2 + 1] = OBSTACLE_PULSE_DURATION_MS
                amplitudes[i * 2 + 1] = amplitude
            }
            VibrationEffect.createWaveform(timings, amplitudes, -1)
        }

        return HapticPattern(
            effect = effect,
            usedPrimitives = primitiveActive,
            scale = scale,
            cadenceGapMs = gapMs,
            pulseCount = pulseCount
        )
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun composeObstacleApi31(pulseCount: Int, scale: Float, gapMs: Long): VibrationEffect {
        val composition = VibrationEffect.startComposition()
        for (i in 0 until pulseCount) {
            val delayMs = if (i == 0) 0 else gapMs.toInt()
            composition.addPrimitive(
                VibrationEffect.Composition.PRIMITIVE_LOW_TICK,
                scale,
                delayMs
            )
        }
        return composition.compose()
    }

    companion object {
        private const val OBSTACLE_PULSE_DURATION_MS = 40L
        private const val MIN_OBSTACLE_GAP_MS = 40L
        private const val MAX_OBSTACLE_GAP_MS = 180L
    }
}
