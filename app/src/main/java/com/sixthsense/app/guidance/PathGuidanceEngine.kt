package com.sixthsense.app.guidance

import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.perception.BoundingBox
import com.sixthsense.app.perception.DetectedObstacle
import kotlin.math.abs

enum class SteeringAction {
    STOP_DROP_OFF,
    DUCK_OVERHEAD,
    STOP_BLOCKED,
    STEP_LEFT,
    STEP_RIGHT,
    TURN_LEFT_GOAL,
    TURN_RIGHT_GOAL,
    CONTINUE_STRAIGHT,
    ARRIVED_GOAL,
    HOLD_STATIONARY
}

data class GuidanceInstruction(
    val action: SteeringAction,
    val spokenText: String,
    val urgency: Int,
    val shouldSpeak: Boolean
)

/**
 * Real-time chest-height spatial path-guidance brain.
 * Combines 5-zone depth clearance, hazard priorities, stationary state, and optional
 * offline compass/goal bearing to generate concise step-by-step steering instructions
 * with anti-spam hysteresis so spoken audio stays calm and actionable.
 */
class PathGuidanceEngine(
    private val blockedThresholdM: Float = 1.2f,
    private val centerAvoidThresholdM: Float = 2.0f,
    private val sideCloseThresholdM: Float = 1.1f,
    private val sideOpenThresholdM: Float = 1.8f,
    private val tieBreakToleranceM: Float = 0.4f,
    private val goalTurnThresholdDeg: Float = 25f,
    private val arrivalRadiusM: Float = 3.0f,
    private val criticalRepeatMs: Long = 5_000L,
    private val obstacleRepeatMs: Long = 3_500L,
    private val goalTurnRepeatMs: Long = 5_000L,
    private val clearReassuranceMs: Long = 15_000L,
    private val minGlobalSpokenGapMs: Long = 0L,
    private val minConfirmCount: Int = 1,
    private val headAlertDistanceM: Float = 2.2f,
    private val avoidOverheadWhenClear: Boolean = true
) {
    private var lastAction: SteeringAction? = null
    private var pendingAction: SteeringAction? = null
    private var pendingCount: Int = 0
    private var lastSpokenTimeMs: Long = Long.MIN_VALUE

    fun evaluate(
        zoneDistancesM: Map<SpatialZone, Float>,
        hazards: List<HazardEvent>,
        imuState: ImuState,
        goalBearingDeltaDeg: Float? = null,
        goalDistanceM: Float? = null,
        bypassStationaryGate: Boolean = false,
        timestampMs: Long,
        detectedObstacles: List<DetectedObstacle> = emptyList()
    ): GuidanceInstruction {
        val left = finiteOrClear(zoneDistancesM[SpatialZone.LEFT])
        val center = finiteOrClear(zoneDistancesM[SpatialZone.CENTER])
        val right = finiteOrClear(zoneDistancesM[SpatialZone.RIGHT])

        val hasDropOff = hazards.any { it.type == HazardType.DROP_OFF }
        val headHazard = hazards.firstOrNull { it.type == HazardType.HEAD_HEIGHT && it.distanceM <= headAlertDistanceM }

        val centerObj = bestObjectForZone(detectedObstacles, SpatialZone.CENTER)
        val leftObj = bestObjectForZone(detectedObstacles, SpatialZone.LEFT)
        val rightObj = bestObjectForZone(detectedObstacles, SpatialZone.RIGHT)
        val headObj = bestObjectForZone(detectedObstacles, SpatialZone.UPPER_HEAD)

        val (action, text, urgency) = when {
            goalDistanceM != null && goalDistanceM.isFinite() && goalDistanceM <= arrivalRadiusM -> {
                Triple(SteeringAction.ARRIVED_GOAL, "Arrived at your destination.", 3)
            }

            hasDropOff -> {
                Triple(SteeringAction.STOP_DROP_OFF, "Stop. Drop-off ahead.", 3)
            }

            headHazard != null -> {
                val objName = headObj?.label?.replaceFirstChar { it.uppercase() } ?: "Low obstacle"
                val canSidestep = avoidOverheadWhenClear && (left >= sideOpenThresholdM || right >= sideOpenThresholdM)
                if (canSidestep) {
                    val chooseRight = chooseRightSide(left, right, goalBearingDeltaDeg)
                    val side = if (chooseRight) "right" else "left"
                    val action = if (chooseRight) SteeringAction.STEP_RIGHT else SteeringAction.STEP_LEFT
                    val stepHint = estimateSteps(headObj?.boundingBox, headHazard.distanceM)
                    Triple(
                        action,
                        String.format("%s ahead. Move %s %s for a clear path.", objName, stepHint, side),
                        2
                    )
                } else {
                    Triple(
                        SteeringAction.DUCK_OVERHEAD,
                        String.format("Watch your head. %s at %.1f meters.", objName, headHazard.distanceM),
                        3
                    )
                }
            }

            imuState.isStationary && !bypassStationaryGate -> {
                Triple(SteeringAction.HOLD_STATIONARY, "Standing still. Path paused.", 0)
            }

            left < blockedThresholdM && center < blockedThresholdM && right < blockedThresholdM -> {
                val objName = centerObj?.label?.replaceFirstChar { it.uppercase() } ?: "Blocked"
                Triple(SteeringAction.STOP_BLOCKED, "Stop. $objName ahead. Turn left or right.", 3)
            }

            center < centerAvoidThresholdM -> {
                val chooseRight = chooseRightSide(left, right, goalBearingDeltaDeg)
                val objName = centerObj?.label?.replaceFirstChar { it.uppercase() } ?: "Obstacle"
                val stepHint = estimateSteps(centerObj?.boundingBox, center)
                if (chooseRight) {
                    Triple(
                        SteeringAction.STEP_RIGHT,
                        String.format("%s ahead at %.1f meters. Move %s right.", objName, center, stepHint),
                        2
                    )
                } else {
                    Triple(
                        SteeringAction.STEP_LEFT,
                        String.format("%s ahead at %.1f meters. Move %s left.", objName, center, stepHint),
                        2
                    )
                }
            }

            left < sideCloseThresholdM && right >= sideOpenThresholdM -> {
                val objName = leftObj?.label?.replaceFirstChar { it.uppercase() } ?: "Obstacle"
                val stepHint = estimateSteps(leftObj?.boundingBox, left)
                Triple(
                    SteeringAction.STEP_RIGHT,
                    String.format("%s on left at %.1f meters. Move %s right.", objName, left, stepHint),
                    2
                )
            }

            right < sideCloseThresholdM && left >= sideOpenThresholdM -> {
                val objName = rightObj?.label?.replaceFirstChar { it.uppercase() } ?: "Obstacle"
                val stepHint = estimateSteps(rightObj?.boundingBox, right)
                Triple(
                    SteeringAction.STEP_LEFT,
                    String.format("%s on right at %.1f meters. Move %s left.", objName, right, stepHint),
                    2
                )
            }

            goalBearingDeltaDeg != null && goalBearingDeltaDeg.isFinite() && abs(goalBearingDeltaDeg) > goalTurnThresholdDeg -> {
                val distSuffix = if (goalDistanceM != null && goalDistanceM.isFinite()) {
                    ", ${goalDistanceM.toInt()} meters"
                } else {
                    ""
                }
                if (goalBearingDeltaDeg > 0f) {
                    Triple(SteeringAction.TURN_RIGHT_GOAL, "Turn right slightly toward goal$distSuffix.", 1)
                } else {
                    Triple(SteeringAction.TURN_LEFT_GOAL, "Turn left slightly toward goal$distSuffix.", 1)
                }
            }

            else -> {
                Triple(SteeringAction.CONTINUE_STRAIGHT, "Path clear. Keep straight.", 1)
            }
        }

        if (action == pendingAction) {
            pendingCount++
        } else {
            pendingAction = action
            pendingCount = 1
        }
        val confirmed = if (lastAction == null) true else pendingCount >= minConfirmCount

        val shouldSpeak = confirmed && shouldEmitSpeech(action, urgency, timestampMs)
        if (shouldSpeak) {
            lastAction = action
            lastSpokenTimeMs = timestampMs
        } else if (action == SteeringAction.HOLD_STATIONARY) {
            lastAction = action
        }

        return GuidanceInstruction(
            action = action,
            spokenText = text,
            urgency = urgency,
            shouldSpeak = shouldSpeak
        )
    }

    fun reset() {
        lastAction = null
        pendingAction = null
        pendingCount = 0
        lastSpokenTimeMs = Long.MIN_VALUE
    }

    private fun chooseRightSide(leftM: Float, rightM: Float, goalBearingDeltaDeg: Float?): Boolean {
        val diff = abs(rightM - leftM)
        if (diff <= tieBreakToleranceM && goalBearingDeltaDeg != null && goalBearingDeltaDeg.isFinite()) {
            return goalBearingDeltaDeg >= 0f
        }
        return rightM >= leftM
    }

    private fun shouldEmitSpeech(action: SteeringAction, urgency: Int, timestampMs: Long): Boolean {
        if (action == SteeringAction.HOLD_STATIONARY) return false
        if (lastSpokenTimeMs == Long.MIN_VALUE) return true
        val elapsed = timestampMs - lastSpokenTimeMs

        if (action != lastAction) {
            // Immediate announcement when state changes to a meaningful instruction, respecting global anti-chatter gap
            if (elapsed < minGlobalSpokenGapMs && action != SteeringAction.STOP_DROP_OFF) return false
            return urgency >= 2 || elapsed >= 800L
        }

        val minRepeatMs = when (action) {
            SteeringAction.STOP_DROP_OFF,
            SteeringAction.DUCK_OVERHEAD,
            SteeringAction.STOP_BLOCKED,
            SteeringAction.ARRIVED_GOAL -> criticalRepeatMs

            SteeringAction.STEP_LEFT,
            SteeringAction.STEP_RIGHT -> obstacleRepeatMs

            SteeringAction.TURN_LEFT_GOAL,
            SteeringAction.TURN_RIGHT_GOAL -> goalTurnRepeatMs

            SteeringAction.CONTINUE_STRAIGHT -> clearReassuranceMs
            SteeringAction.HOLD_STATIONARY -> Long.MAX_VALUE
        }
        return elapsed >= minRepeatMs
    }

    private fun bestObjectForZone(detections: List<DetectedObstacle>, zone: SpatialZone): DetectedObstacle? =
        detections
            .filter { it.zone == zone && !it.label.startsWith("object_") }
            .maxByOrNull { it.confidence }

    private fun estimateSteps(box: BoundingBox?, distanceM: Float): String {
        val width = box?.clamped()?.width ?: 0.3f
        return when {
            width >= 0.45f || distanceM < 1.0f -> "2 steps"
            width >= 0.20f || distanceM < 1.8f -> "1 step"
            else -> "half step"
        }
    }

    private fun finiteOrClear(value: Float?): Float =
        if (value != null && value.isFinite() && value > 0f) value else CLEAR_DISTANCE_M

    companion object {
        private const val CLEAR_DISTANCE_M = 10.0f
    }
}
