package com.sixthsense.app.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ProximityAudioRouterTest {

    private class FakeAudioRoutingBackend : AudioRoutingBackend {
        var btConnected: Boolean = false
        var earpieceCalls: Int = 0
        var btCalls: Int = 0
        var restoredNormalCalls: Int = 0

        override fun isBluetoothOpenEarConnected(): Boolean = btConnected
        override fun routeToEarpiece() {
            earpieceCalls++
        }
        override fun routeToBluetooth() {
            btCalls++
        }
        override fun setModeNormalAndClear() {
            restoredNormalCalls++
        }
    }

    @Test
    fun proximityStateMachineHandlesFarNearAndBluetooth() {
        val backend = FakeAudioRoutingBackend()
        var cues = 0
        val router = ProximityAudioRouter(backend = backend, onRaiseToEarCue = { cues++ })

        // FAR, no BT -> HELD_PRIVATE
        val r1 = router.evaluateProximity(distanceCm = 5.0f, maxRangeCm = 5.0f)
        assertEquals(AudioRoute.HELD_PRIVATE, r1)
        assertEquals(1, cues)
        assertEquals(0, backend.earpieceCalls)

        // NEAR (< min(2.5, 5.0)), no BT -> EARPIECE + MODE_IN_COMMUNICATION
        val r2 = router.evaluateProximity(distanceCm = 1.0f, maxRangeCm = 5.0f)
        assertEquals(AudioRoute.EARPIECE, r2)
        assertEquals(1, backend.earpieceCalls)

        // FAR, BT connected -> BLUETOOTH_OPEN_EAR regardless of proximity
        backend.btConnected = true
        val r3 = router.evaluateProximity(distanceCm = 5.0f, maxRangeCm = 5.0f)
        assertEquals(AudioRoute.BLUETOOTH_OPEN_EAR, r3)
        assertEquals(1, backend.btCalls)

        // Also test sensor with maxRange < 2.5cm (e.g. binary 0cm / 1cm)
        backend.btConnected = false
        val r4 = router.evaluateProximity(distanceCm = 0.0f, maxRangeCm = 1.0f)
        assertEquals(AudioRoute.EARPIECE, r4)
        val r5 = router.evaluateProximity(distanceCm = 1.0f, maxRangeCm = 1.0f)
        assertEquals(AudioRoute.HELD_PRIVATE, r5)
    }

    @Test
    fun stopRestoresAudioModeNormalAndClearsDevice() {
        val backend = FakeAudioRoutingBackend()
        val router = ProximityAudioRouter(backend = backend)
        router.evaluateProximity(distanceCm = 0.5f, maxRangeCm = 5.0f)
        assertEquals(AudioRoute.EARPIECE, router.currentRoute.value)

        router.stop()
        assertTrue(backend.restoredNormalCalls >= 1)
        assertEquals(AudioRoute.HELD_PRIVATE, router.currentRoute.value)
    }
}
