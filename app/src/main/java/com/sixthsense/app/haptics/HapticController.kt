package com.sixthsense.app.haptics

import android.os.Build
import android.os.SystemClock
import android.os.VibrationAttributes
import android.os.Vibrator
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone

enum class SuppressionReason {
    NONE,
    NO_HAZARD,
    OUT_OF_RANGE,
    STATIONARY,
    COOLDOWN
}

data class DispatchOutcome(
    val dispatched: HazardEvent?,
    val reason: SuppressionReason
)

/**
 * Priority-arbitrated haptic dispatcher with cooldown gating, critical preemption,
 * and stationary suppression for non-critical obstacles.
 */
class HapticController(
    private val vibrator: Vibrator,
    private val vocabulary: HapticVocabulary = HapticVocabulary(vibrator),
    private val cooldownMs: Long = AppConfig.HAPTIC_COOLDOWN_MS,
    private val clockMs: () -> Long = { SystemClock.elapsedRealtime() }
) {
    private var lastPulseTimeMs: Long = Long.MIN_VALUE
    private var lastPriority: Int = Int.MIN_VALUE

    fun dispatch(event: HazardEvent, imuState: ImuState): Boolean =
        dispatchWithOutcome(event, imuState, bypassStationaryGate = false).dispatched != null

    fun dispatchWithOutcome(
        event: HazardEvent,
        imuState: ImuState,
        bypassStationaryGate: Boolean = false
    ): DispatchOutcome {
        val priority = priorityOf(event)

        if (!bypassStationaryGate && imuState.isStationary && priority < PRIORITY_HEAD_HEIGHT) {
            return DispatchOutcome(null, SuppressionReason.STATIONARY)
        }

        val pattern = vocabulary.buildPattern(event)
            ?: return DispatchOutcome(null, SuppressionReason.OUT_OF_RANGE)

        val nowMs = clockMs()
        val elapsedSinceLast = if (lastPulseTimeMs == Long.MIN_VALUE) {
            Long.MAX_VALUE
        } else {
            nowMs - lastPulseTimeMs
        }

        val isCriticalPreemption = priority >= PRIORITY_HEAD_HEIGHT && priority > lastPriority
        val minEffectiveCooldown = if (lastPriority >= PRIORITY_DROP_OFF && priority == lastPriority) {
            maxOf(cooldownMs, 380L)
        } else {
            cooldownMs
        }
        if (elapsedSinceLast < minEffectiveCooldown && !isCriticalPreemption) {
            return DispatchOutcome(null, SuppressionReason.COOLDOWN)
        }

        vibrateWithAccessibilityUsage(pattern.effect)
        lastPulseTimeMs = nowMs
        lastPriority = priority
        return DispatchOutcome(event, SuppressionReason.NONE)
    }

    private fun vibrateWithAccessibilityUsage(effect: android.os.VibrationEffect) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val attrs = VibrationAttributes.Builder()
                .setUsage(VibrationAttributes.USAGE_ACCESSIBILITY)
                .build()
            vibrator.vibrate(effect, attrs)
        } else {
            vibrator.vibrate(effect)
        }
    }

    fun dispatchHighestPriority(events: List<HazardEvent>, imuState: ImuState): HazardEvent? =
        dispatchHighestPriorityWithOutcome(events, imuState, bypassStationaryGate = false).dispatched

    fun dispatchHighestPriorityWithOutcome(
        events: List<HazardEvent>,
        imuState: ImuState,
        bypassStationaryGate: Boolean = false
    ): DispatchOutcome {
        if (events.isEmpty()) return DispatchOutcome(null, SuppressionReason.NO_HAZARD)
        val candidate = events
            .filter { it.distanceM.isFinite() && it.distanceM <= AppConfig.MAX_ENVELOPE_METERS }
            .sortedWith(
                compareByDescending<HazardEvent> { priorityOf(it) }
                    .thenBy { it.distanceM }
            )
            .firstOrNull() ?: return DispatchOutcome(null, SuppressionReason.OUT_OF_RANGE)

        return dispatchWithOutcome(candidate, imuState, bypassStationaryGate)
    }

    fun cancel() {
        vibrator.cancel()
        lastPulseTimeMs = Long.MIN_VALUE
        lastPriority = Int.MIN_VALUE
    }

    companion object {
        const val PRIORITY_DROP_OFF = 3
        const val PRIORITY_HEAD_HEIGHT = 2
        const val PRIORITY_CENTER_OBSTACLE = 1
        const val PRIORITY_SIDE_OBSTACLE = 0

        fun priorityOf(event: HazardEvent): Int = when (event.type) {
            HazardType.DROP_OFF -> PRIORITY_DROP_OFF
            HazardType.HEAD_HEIGHT -> PRIORITY_HEAD_HEIGHT
            HazardType.OBSTACLE -> when (event.zone) {
                SpatialZone.CENTER -> PRIORITY_CENTER_OBSTACLE
                SpatialZone.UPPER_HEAD -> PRIORITY_HEAD_HEIGHT
                SpatialZone.LEFT, SpatialZone.RIGHT, SpatialZone.LOWER_GROUND -> PRIORITY_SIDE_OBSTACLE
            }
        }
    }
}
