package com.sixthsense.app.guidance

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GoalNavigationMathTest {

    @Test
    fun haversineAndBearingComputeAccurateWalkingVector() {
        // ~111m due north
        val dist = CompassGeoMath.distanceMeters(12.9700, 77.5900, 12.9710, 77.5900)
        assertEquals(111.2f, dist, 2.0f)

        val bearingNorth = CompassGeoMath.bearingDegrees(12.9700, 77.5900, 12.9710, 77.5900)
        assertEquals(0f, bearingNorth, 1.0f)

        val bearingEast = CompassGeoMath.bearingDegrees(12.9700, 77.5900, 12.9700, 77.5910)
        assertEquals(90f, bearingEast, 1.0f)
    }

    @Test
    fun normalizeAngleDeltaHandlesWrapAround() {
        assertEquals(20f, CompassGeoMath.normalizeAngleDelta(10f, 350f), 0.01f)
        assertEquals(-20f, CompassGeoMath.normalizeAngleDelta(350f, 10f), 0.01f)
        assertEquals(-45f, CompassGeoMath.normalizeAngleDelta(45f, 90f), 0.01f)
    }

    @Test
    fun parseGeoUriExtractsOfflineDestinationCoordinatesAndLabel() {
        val goal = CompassGeoMath.parseGeoUri("geo:12.9716,77.5946?q=12.9716,77.5946(MG+Road+Metro)")
        assertNotNull(goal)
        assertEquals(12.9716, goal!!.targetLat!!, 0.0001)
        assertEquals(77.5946, goal.targetLon!!, 0.0001)
        assertEquals("MG Road Metro", goal.label)

        val navGoal = CompassGeoMath.parseGeoUri("google.navigation:q=12.9352,77.6245")
        assertNotNull(navGoal)
        assertTrue(navGoal!!.targetLat!! > 12.9)

        assertNull(CompassGeoMath.parseGeoUri("https://example.com"))
    }
}
