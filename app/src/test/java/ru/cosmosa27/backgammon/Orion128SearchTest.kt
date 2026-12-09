package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Test

class Orion128SearchTest {
    @Test
    fun fullTurnSearchAlwaysReturnsALegalFirstMove() {
        val position = Position.initial()
        val side = Side.WHITE
        val dice = listOf(2, 5)
        val legalFirstMoves = Rules.legalMoves(position, side, dice, 0)
        val chosen = Orion128Search.chooseMove(
            position = position,
            side = side,
            dice = dice,
            headMoves = 0,
            allowTwoFromHead = false,
            legalFirstMoves = legalFirstMoves,
            evaluator = NeuralPositionEvaluator(hidden = 16, seed = 128)
        )
        assertTrue("Orion128 must return one of the legal first moves", chosen in legalFirstMoves)
    }
}
