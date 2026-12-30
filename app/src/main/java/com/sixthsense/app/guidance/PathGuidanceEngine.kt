package com.sixthsense.app.guidance

import com.sixthsense.app.core.model.HazardEvent
import com.sixthsense.app.core.model.HazardType
import com.sixthsense.app.core.model.ImuState
import com.sixthsense.app.core.model.SpatialZone
import com.sixthsense.app.perception.DetectedObstacle
import com.sixthsense.app.perception.FrameQuality
import com.sixthsense.app.perception.LiteRtObstacleDetector
import kotlin.math.abs

enum class SteeringAction {
    CAMERA_BLOCKED,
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
    private val avoidOverheadWhenClear: Boolean = true,
    private val clearancePlanner: LateralClearancePlanner = LateralClearancePlanner()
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
        detectedObstacles: List<DetectedObstacle> = emptyList(),
        horizontalDepthProfile: FloatArray? = null,
        activeGoalLabel: String? = null,
        frameQuality: FrameQuality = FrameQuality.GOOD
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
        val dropHazard = hazards.firstOrNull { it.type == HazardType.DROP_OFF }
        val goalName = activeGoalLabel?.takeIf { it.isNotBlank() } ?: "goal"

        val (action, text, urgency) = when {
            frameQuality == FrameQuality.BLOCKED -> {
                Triple(
                    SteeringAction.CAMERA_BLOCKED,
                    "Camera blocked. Uncover the lens to continue navigation.",
                    3
                )
            }

            frameQuality == FrameQuality.TOO_DARK -> {
                Triple(
                    SteeringAction.CAMERA_BLOCKED,
                    "Too dark to see clearly. Move to better light or check the lens.",
                    3
                )
            }

            goalDistanceM != null && goalDistanceM.isFinite() && goalDistanceM <= arrivalRadiusM -> {
                Triple(SteeringAction.ARRIVED_GOAL, "Arrived at $goalName, within ${arrivalRadiusM.toInt()} meters.", 3)
            }

            hasDropOff -> {
                val distStr = clearancePlanner.formatDistance(dropHazard?.distanceM ?: 1.2f)
                Triple(
                    SteeringAction.STOP_DROP_OFF,
                    "Stop. Drop-off ahead, $distStr.",
                    3
                )
            }

            headHazard != null -> {
                val objName = displayLabel(headObj, "Low obstacle")
                val distStr = clearancePlanner.formatDistance(headHazard.distanceM)
                val clock = clearancePlanner.clockPositionFor(headObj?.boundingBox?.clamped()?.centerX ?: 0.5f)
                val canSidestep = avoidOverheadWhenClear && (left >= sideOpenThresholdM || right >= sideOpenThresholdM)
                if (canSidestep) {
                    val chooseRight = chooseRightSide(left, right, goalBearingDeltaDeg)
                    val side = if (chooseRight) ClearanceSide.RIGHT else ClearanceSide.LEFT
                    val sideWord = if (chooseRight) "right" else "left"
                    val clearDist = if (chooseRight) right else left
                    val action = if (chooseRight) SteeringAction.STEP_RIGHT else SteeringAction.STEP_LEFT
                    val plan = clearancePlanner.computeShiftForBox(headObj?.boundingBox, headHazard.distanceM, side, clearDist)
                    val text = if (headHazard.distanceM < URGENT_DISTANCE_M) {
                        "$objName, $clock o'clock, $distStr. ${plan.stepLabel.replaceFirstChar { it.uppercase() }} $sideWord."
                    } else {
                        val clearTail = formatClearanceTail(clearDist)
                        "$objName at $clock o'clock, $distStr. Move ${plan.stepLabel} $sideWord, about ${formatMetersShort(plan.shiftMeters)}, $clearTail then continue straight."
                    }
                    Triple(action, text, 2)
                } else {
                    Triple(
                        SteeringAction.DUCK_OVERHEAD,
                        "Watch your head, $distStr. Both sides tight.",
                        3
                    )
                }
            }

            imuState.isStationary && !bypassStationaryGate -> {
                Triple(SteeringAction.HOLD_STATIONARY, "Standing still. Path paused.", 0)
            }

            left < blockedThresholdM && center < blockedThresholdM && right < blockedThresholdM -> {
                val objName = displayLabel(centerObj, "Path")
                val distStr = clearancePlanner.formatDistance(minOf(left, center, right))
                Triple(
                    SteeringAction.STOP_BLOCKED,
                    "Stop. $objName blocked, $distStr.",
                    3
                )
            }

            center < centerAvoidThresholdM -> {
                val profilePlan = horizontalDepthProfile?.let {
                    clearancePlanner.planBestOpening(it, center, goalBearingDeltaDeg)
                }
                val chooseRight = when {
                    profilePlan != null && profilePlan.side != ClearanceSide.CENTER -> profilePlan.side == ClearanceSide.RIGHT
                    else -> chooseRightSide(left, right, goalBearingDeltaDeg)
                }
                val side = if (chooseRight) ClearanceSide.RIGHT else ClearanceSide.LEFT
                val sideWord = if (chooseRight) "right" else "left"
                val clearDist = maxOf(if (chooseRight) right else left, profilePlan?.targetClearanceMeters ?: 0f)
                val boxPlan = clearancePlanner.computeShiftForBox(centerObj?.boundingBox, center, side, clearDist)
                val effectiveShiftM = if (centerObj == null && profilePlan != null && profilePlan.side == side) {
                    profilePlan.shiftMeters
                } else {
                    boxPlan.shiftMeters
                }
                val effectiveStepLabel = if (centerObj == null && profilePlan != null && profilePlan.side == side) {
                    profilePlan.stepLabel
                } else {
                    boxPlan.stepLabel
                }
                val objName = displayLabel(centerObj, "Obstacle")
                val distStr = clearancePlanner.formatDistance(center)
                val action = if (chooseRight) SteeringAction.STEP_RIGHT else SteeringAction.STEP_LEFT
                val text = if (center < URGENT_DISTANCE_M && activeGoalLabel.isNullOrBlank()) {
                    "$objName, ${boxPlan.clockPosition} o'clock, $distStr. ${effectiveStepLabel.replaceFirstChar { it.uppercase() }} $sideWord."
                } else {
                    val clearTail = formatClearanceTail(clearDist)
                    val followUp = formatGoalFollowUp(goalBearingDeltaDeg, goalDistanceM, goalName)
                    "$objName at ${boxPlan.clockPosition} o'clock, $distStr. Move $effectiveStepLabel $sideWord, about ${formatMetersShort(effectiveShiftM)}, $clearTail $followUp"
                }
                Triple(action, text, 2)
            }

            left < sideCloseThresholdM && right >= sideOpenThresholdM -> {
                val objName = displayLabel(leftObj, "Obstacle")
                val distStr = clearancePlanner.formatDistance(left)
                val plan = clearancePlanner.computeShiftForBox(leftObj?.boundingBox, left, ClearanceSide.RIGHT, right)
                val clock = clearancePlanner.clockPositionFor(leftObj?.boundingBox?.clamped()?.centerX ?: 0.25f)
                val text = if (left < URGENT_DISTANCE_M) {
                    "$objName, $clock o'clock, $distStr. ${plan.stepLabel.replaceFirstChar { it.uppercase() }} right."
                } else {
                    "$objName at $clock o'clock, $distStr. Shift ${plan.stepLabel} right, about ${formatMetersShort(plan.shiftMeters)}, ${formatClearanceTail(right)} then keep straight."
                }
                Triple(SteeringAction.STEP_RIGHT, text, 2)
            }

            right < sideCloseThresholdM && left >= sideOpenThresholdM -> {
                val objName = displayLabel(rightObj, "Obstacle")
                val distStr = clearancePlanner.formatDistance(right)
                val plan = clearancePlanner.computeShiftForBox(rightObj?.boundingBox, right, ClearanceSide.LEFT, left)
                val clock = clearancePlanner.clockPositionFor(rightObj?.boundingBox?.clamped()?.centerX ?: 0.75f)
                val text = if (right < URGENT_DISTANCE_M) {
                    "$objName, $clock o'clock, $distStr. ${plan.stepLabel.replaceFirstChar { it.uppercase() }} left."
                } else {
                    "$objName at $clock o'clock, $distStr. Shift ${plan.stepLabel} left, about ${formatMetersShort(plan.shiftMeters)}, ${formatClearanceTail(left)} then keep straight."
                }
                Triple(SteeringAction.STEP_LEFT, text, 2)
            }

            goalBearingDeltaDeg != null && goalBearingDeltaDeg.isFinite() && abs(goalBearingDeltaDeg) > goalTurnThresholdDeg -> {
                val deg = abs(goalBearingDeltaDeg).toInt()
                val distPart = if (goalDistanceM != null && goalDistanceM.isFinite()) {
                    ", ${goalDistanceM.toInt()} meters away"
                } else {
                    ""
                }
                val clearStr = clearancePlanner.formatDistance(center)
                if (goalBearingDeltaDeg > 0f) {
                    Triple(SteeringAction.TURN_RIGHT_GOAL, "Path clear for $clearStr. Turn $deg degrees right toward $goalName$distPart.", 1)
                } else {
                    Triple(SteeringAction.TURN_LEFT_GOAL, "Path clear for $clearStr. Turn $deg degrees left toward $goalName$distPart.", 1)
                }
            }

            else -> {
                val clearStr = clearancePlanner.formatDistance(center.coerceAtMost(6.0f))
                Triple(SteeringAction.CONTINUE_STRAIGHT, "Path clear ahead for $clearStr. Keep straight.", 1)
            }
        }

        if (action == pendingAction) {
            pendingCount++
        } else {
            pendingAction = action
            pendingCount = 1
        }
        val confirmed = if (lastAction == null || action == SteeringAction.CAMERA_BLOCKED) true else pendingCount >= minConfirmCount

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
            if (elapsed < minGlobalSpokenGapMs &&
                action != SteeringAction.STOP_DROP_OFF &&
                action != SteeringAction.CAMERA_BLOCKED
            ) return false
            return urgency >= 2 || elapsed >= 800L
        }

        val minRepeatMs = when (action) {
            SteeringAction.CAMERA_BLOCKED,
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
            .filter {
                it.zone == zone &&
                    !it.label.startsWith("object_") &&
                    it.label in LiteRtObstacleDetector.OUTDOOR_NAV_LABELS
            }
            .maxByOrNull { it.confidence }

    private fun displayLabel(obj: DetectedObstacle?, fallback: String): String =
        obj?.label?.takeIf { it in LiteRtObstacleDetector.OUTDOOR_NAV_LABELS }
            ?.replaceFirstChar { it.uppercase() }
            ?: fallback

    private fun formatMetersShort(m: Float): String =
        clearancePlanner.formatDistance(m)

    private fun formatClearanceTail(clearDistM: Float): String {
        val capped = clearDistM.coerceAtMost(6.0f)
        return "clear for ${clearancePlanner.formatDistance(capped)},"
    }

    private fun formatGoalFollowUp(goalDeltaDeg: Float?, goalDistM: Float?, goalName: String): String {
        if (goalDeltaDeg != null && goalDeltaDeg.isFinite() && abs(goalDeltaDeg) > goalTurnThresholdDeg) {
            val dir = if (goalDeltaDeg > 0f) "right" else "left"
            return "then angle ${abs(goalDeltaDeg).toInt()} degrees $dir toward $goalName."
        }
        return if (goalDistM != null && goalDistM.isFinite()) {
            "then continue straight toward $goalName."
        } else {
            "then continue straight."
        }
    }

    private fun finiteOrClear(value: Float?): Float =
        if (value != null && value.isFinite() && value > 0f) value else CLEAR_DISTANCE_M

    companion object {
        private const val CLEAR_DISTANCE_M = 10.0f
        private const val URGENT_DISTANCE_M = 1.6f
    }
}
