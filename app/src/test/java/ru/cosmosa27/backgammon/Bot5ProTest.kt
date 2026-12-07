package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Test

class Bot5ProTest {
    @Test
    fun selectsOnlyLegalOpeningMove() {
        val position = Position.initial()
        val side = Side.WHITE
        val dice = listOf(1, 2)
        val legal = Rules.legalMoves(position, side, dice, headMoves = 0)

        assertTrue("Initial position must have legal moves", legal.isNotEmpty())
        val selected = Bot5Pro.chooseMove(
            position = position,
            side = side,
            legalFirstMoves = legal,
            dice = dice,
            headMoves = 0
        )

        assertTrue("Bot5 Pro selected a move outside the legal set", selected in legal)
    }
}
