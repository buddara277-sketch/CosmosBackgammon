package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NardeAiFeatureCompatibilityTest {
    @Test
    fun canonicalFeaturesMatchNardeAiLayoutForBothSides() {
        for (side in Side.values()) {
            val board = MutableList(24) { 0 }
            board[side.head] = 7 * side.sign
            board[side.pointAt(12)] = -9 * side.sign
            val position = if (side == Side.WHITE) {
                Position(board, whiteOff = 3, blackOff = 7)
            } else {
                Position(board, whiteOff = 3, blackOff = 7)
            }

            val features = NeuralPositionEvaluator.encodeNardeAiCompatible(position, side)
            val headBase = 23 * 8
            val opponentBase = 11 * 8

            assertEquals(1f, features[headBase], 0f)
            assertEquals(1f, features[headBase + 1], 0f)
            assertEquals(1f, features[headBase + 2], 0f)
            assertEquals(2f, features[headBase + 3], 0f) // (7 - 3) / 2
            assertEquals(1f, features[opponentBase + 4], 0f)
            assertEquals(1f, features[opponentBase + 5], 0f)
            assertEquals(1f, features[opponentBase + 6], 0f)
            assertEquals(3f, features[opponentBase + 7], 0f) // (9 - 3) / 2
            assertEquals(position.off(side) / 15f, features[192], 0f)
            assertEquals(position.off(side.opponent()) / 15f, features[193], 0f)
        }
    }

    @Test
    fun nardeAiEncoderIsColorSwapAndRotationInvariant() {
        val board = MutableList(24) { 0 }
        board[Side.WHITE.head] = 7
        board[Side.WHITE.pointAt(8)] = 2
        board[Side.BLACK.head] = -5
        board[Side.BLACK.pointAt(11)] = -3
        val original = Position(board, whiteOff = 6, blackOff = 7)

        val mirroredBoard = MutableList(24) { 0 }
        for (point in 0 until 24) {
            val canonical = (23 - Side.WHITE.progress(point) + 24) % 24
            val mirroredPoint = (0 until 24).first {
                (23 - Side.BLACK.progress(it) + 24) % 24 == canonical
            }
            mirroredBoard[mirroredPoint] = -original.points[point]
        }
        val mirrored = Position(
            mirroredBoard,
            whiteOff = original.blackOff,
            blackOff = original.whiteOff
        )
        val whiteFeatures = NeuralPositionEvaluator.encodeNardeAiCompatible(original, Side.WHITE)
        val blackFeatures = NeuralPositionEvaluator.encodeNardeAiCompatible(mirrored, Side.BLACK)
        assertTrue(whiteFeatures.contentEquals(blackFeatures))
    }

    @Test
    fun legacyEncoderRemainsDistinctForStackedCheckers() {
        val board = MutableList(24) { 0 }
        board[Side.WHITE.head] = 7
        val position = Position(board)
        val legacy = NeuralPositionEvaluator.encode(position, Side.WHITE)
        val compatible = NeuralPositionEvaluator.encodeNardeAiCompatible(position, Side.WHITE)

        assertEquals(1f, legacy[23 * 8 + 3], 0f)
        assertEquals(2f, compatible[23 * 8 + 3], 0f)
        assertTrue(legacy[23 * 8 + 3] != compatible[23 * 8 + 3])
    }
}
