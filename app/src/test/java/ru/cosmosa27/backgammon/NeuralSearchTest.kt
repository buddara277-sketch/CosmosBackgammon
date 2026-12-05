package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralSearchTest {

    @Test
    fun expectiminimaxEnumeratesAllTwentyOneWeightedDiceOutcomes() {
        val outcomes = NeuralExpectiminimax.allDiceOutcomes
        assertEquals(21, outcomes.size)
        assertEquals(36, outcomes.sumOf { it.weight })
        assertEquals(6, outcomes.count { it.dice.size == 4 })
        assertEquals(15, outcomes.count { it.dice.size == 2 })
    }

    @Test
    fun neuralExpectiminimaxReturnsOnlyLegalMove() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        val selected = NeuralExpectiminimax.chooseMove(
            position = position,
            side = Side.BLACK,
            dice = dice,
            headMoves = 0,
            allowTwoFromHead = false,
            legalFirstMoves = legal,
            evaluator = NeuralPositionEvaluator(hidden = 16, seed = 41),
            depth = 1
        )
        assertTrue(selected in legal)
    }
}
