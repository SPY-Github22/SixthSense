package com.sixthsense.app.haptics

import android.os.SystemClock
import android.os.Vibrator
import com.sixthsense.app.core.config.AppConfig
import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone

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

    /**
     * Evaluates a hazard event against priority, cooldown, and stationary rules.
     * @return true if a haptic pulse was dispatched, false if suppressed or out of range.
     */
    fun dispatch(event: HazardEvent, imuState: ImuState): Boolean {
        val priority = priorityOf(event)

        // Suppress non-critical obstacle alerts while stationary.
        if (imuState.isStationary && priority < PRIORITY_HEAD_HEIGHT) {
            return false
        }

        val pattern = vocabulary.buildPattern(event) ?: return false

        val nowMs = clockMs()
        val elapsedSinceLast = if (lastPulseTimeMs == Long.MIN_VALUE) {
            Long.MAX_VALUE
        } else {
            nowMs - lastPulseTimeMs
        }

        val isCriticalPreemption = priority >= PRIORITY_HEAD_HEIGHT && priority > lastPriority
        if (elapsedSinceLast < cooldownMs && !isCriticalPreemption) {
            return false
        }

        vibrator.vibrate(pattern.effect)
        lastPulseTimeMs = nowMs
        lastPriority = priority
        return true
    }

    /**
     * Arbitrates a batch of hazards from a single frame and dispatches the highest-priority valid event.
     */
    fun dispatchHighestPriority(events: List<HazardEvent>, imuState: ImuState): HazardEvent? {
        val candidate = events
            .filter { it.distanceM.isFinite() && it.distanceM <= AppConfig.MAX_ENVELOPE_METERS }
            .sortedWith(
                compareByDescending<HazardEvent> { priorityOf(it) }
                    .thenBy { it.distanceM }
            )
            .firstOrNull() ?: return null

        return if (dispatch(candidate, imuState)) candidate else null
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
