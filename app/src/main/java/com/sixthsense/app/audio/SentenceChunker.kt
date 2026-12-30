package com.sixthsense.app.audio

/**
 * Buffers streaming VLM text tokens and emits complete sentences immediately upon
 * encountering terminal punctuation ('.', '?', '!'), minimizing time-to-first-speech.
 */
class SentenceChunker {
    private val buffer = StringBuilder()

    /**
     * Appends [token] and returns zero or more completed sentences ready for immediate TTS.
     */
    fun append(token: String): List<String> {
        if (token.isEmpty()) return emptyList()
        buffer.append(token)

        val emitted = mutableListOf<String>()
        while (true) {
            val splitIdx = findSentenceEndIndex(buffer)
            if (splitIdx < 0) break
            val sentence = buffer.substring(0, splitIdx + 1).trim()
            buffer.delete(0, splitIdx + 1)
            // Trim leading whitespace before next buffered fragment
            while (buffer.isNotEmpty() && buffer[0].isWhitespace()) {
                buffer.deleteCharAt(0)
            }
            if (sentence.isNotEmpty()) {
                emitted += sentence
            }
        }
        return emitted
    }

    /**
     * Flushes any trailing incomplete text remaining when the VLM stream finishes.
     */
    fun flush(): String? {
        val remaining = buffer.toString().trim()
        buffer.setLength(0)
        return remaining.takeIf { it.isNotEmpty() }
    }

    fun reset() {
        buffer.setLength(0)
    }

    private fun findSentenceEndIndex(text: CharSequence): Int {
        for (i in text.indices) {
            val c = text[i]
            if (c == '.' || c == '?' || c == '!') {
                // Skip decimal points like "2.5"
                if (c == '.' && i > 0 && i + 1 < text.length &&
                    text[i - 1].isDigit() && text[i + 1].isDigit()
                ) {
                    continue
                }
                return i
            }
        }
        return -1
    }
}
