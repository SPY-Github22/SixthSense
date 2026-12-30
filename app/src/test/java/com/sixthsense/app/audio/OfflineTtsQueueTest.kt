package com.sixthsense.app.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OfflineTtsQueueTest {

    @Test
    fun bufferedPrivateSpeechDrainsInOrderOnEarpieceTransition() {
        val buffer = PrivateSpeechBuffer(maxSentences = 4)
        buffer.enqueue("Chair ahead.")
        buffer.enqueue("Doorway on the right.")
        assertEquals(2, buffer.size())

        val replayed = buffer.drainAll()
        assertEquals(listOf("Chair ahead.", "Doorway on the right."), replayed)
        assertEquals(0, buffer.size())
        assertTrue(buffer.drainAll().isEmpty())
    }
}
