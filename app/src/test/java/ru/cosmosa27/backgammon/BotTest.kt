package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Test

class BotTest {

    @Test
    fun everyDifficultySelectsOnlyLegalMovesForAnOrdinaryRoll() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        assertTrue(legal.isNotEmpty())

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertTrue("Уровень $difficulty выбрал недопустимый ход", chosen in legal)
        }
    }

    @Test
    fun everyDifficultySelectsOnlyLegalMovesForADouble() {
        val position = Position.initial()
        val dice = listOf(4, 4, 4, 4)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        assertTrue(legal.isNotEmpty())

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertTrue("Уровень $difficulty выбрал недопустимый ход на дубле", chosen in legal)
        }
    }
}
