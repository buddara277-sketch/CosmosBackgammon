package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralPositionEvaluatorTest {

    @Test
    fun featureVectorHasNardeAi194ShapeAndBoundedValues() {
        val encoded = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
        assertEquals(194, encoded.size)
        assertTrue(encoded.all { it in 0f..1f })
        assertEquals(1f, encoded[23 * 8], 0f)
        assertEquals(1f, encoded[11 * 8 + 4], 0f)
    }

    @Test
    fun mirroredInitialPositionHasSameCanonicalEncodingForBothSides() {
        val initial = Position.initial()
        val white = NeuralPositionEvaluator.encode(initial, Side.WHITE)
        val black = NeuralPositionEvaluator.encode(initial, Side.BLACK)
        assertTrue(white.contentEquals(black))
    }

    @Test
    fun evaluatorIsDeterministicAndReturnsBoundedValue() {
        val evaluator = NeuralPositionEvaluator(seed = 42)
        val position = Position.initial()
        val first = evaluator.value(position, Side.WHITE)
        val second = evaluator.value(position, Side.WHITE)
        assertEquals(first, second, 0.0)
        assertTrue(first in -1.0..1.0)
    }

    @Test
    fun experimentalSearchOnlyReturnsLegalFirstMove() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        val chosen = ExperimentalNeuralSearch.chooseMove(
            position = position,
            side = Side.BLACK,
            dice = dice,
            headMoves = 0,
            allowTwoFromHead = false,
            legalFirstMoves = legal,
            evaluator = NeuralPositionEvaluator(seed = 7)
        )
        assertTrue(chosen in legal)
    }
}
