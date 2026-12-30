package com.sixthsense.app.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SentenceChunkerTest {

    @Test
    fun emitsFirstSentenceImmediatelyUponPeriodWithoutWaitingForStreamEnd() {
        val chunker = SentenceChunker()
        val emitted = mutableListOf<String>()

        assertTrue(chunker.append("Bus ").isEmpty())
        assertTrue(chunker.append("305 ").isEmpty())
        assertTrue(chunker.append("to ").isEmpty())

        val first = chunker.append("Majestic. ")
        assertEquals(listOf("Bus 305 to Majestic."), first)
        emitted += first

        assertTrue(chunker.append("Platform ").isEmpty())
        val second = chunker.append("4.")
        assertEquals(listOf("Platform 4."), second)
        emitted += second

        assertNull(chunker.flush())
        assertEquals(listOf("Bus 305 to Majestic.", "Platform 4."), emitted)
    }

    @Test
    fun preservesDecimalNumbersAndFlushesTrailingFragment() {
        val chunker = SentenceChunker()
        assertTrue(chunker.append("Pole at 2.5 ").isEmpty())
        assertEquals(listOf("Pole at 2.5 meters ahead!"), chunker.append("meters ahead! "))
        assertTrue(chunker.append("Stay left").isEmpty())
        assertEquals("Stay left", chunker.flush())
    }
}
