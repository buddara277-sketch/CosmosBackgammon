package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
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

    @Test
    fun expertRespectsTheSpecialFirstDoubleFromTheHead() {
        val position = Position.initial()
        val dice = listOf(4, 4, 4, 4)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, 0, allowTwoFromHead = true)
        assertTrue(legal.isNotEmpty())

        val chosen = Bot.chooseMove(
            position, Side.WHITE, legal, dice, 0,
            difficulty = 5, allowTwoFromHead = true
        )
        assertTrue("Эксперт выбрал ход вне списка разрешённых первых ходов", chosen in legal)
    }

    @Test
    fun strategicLevelsAreDeterministicForTheSamePositionAndRoll() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)

        for (difficulty in 3..5) {
            val first = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            val second = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertEquals("Уровень $difficulty должен давать повторяемый выбор", first, second)
        }
    }

    @Test
    fun allLevelsReturnLegalMovesForBothSides() {
        val position = Position.initial()
        for (side in Side.values()) {
            val dice = listOf(3, 6)
            val legal = Rules.legalMoves(position, side, dice, 0)
            assertTrue(legal.isNotEmpty())
            for (difficulty in 1..5) {
                val chosen = Bot.chooseMove(position, side, legal, dice, 0, difficulty)
                assertTrue("Сторона $side, уровень $difficulty: ход вне правил", chosen in legal)
            }
        }
    }

    @Test
    fun observedHumanStyleIsTrackedAndResetForANewGame() {
        Bot.resetOpponentStyle()
        assertEquals(0, Bot.opponentStyleSamples())

        val position = Position.initial()
        Bot.observeOpponentMove(position, Side.WHITE, Move(from = 0, to = 2, die = 2))
        Bot.observeOpponentMove(position, Side.WHITE, Move(from = 0, to = 3, die = 3))

        assertEquals(2, Bot.opponentStyleSamples())
        Bot.resetOpponentStyle()
        assertEquals(0, Bot.opponentStyleSamples())
    }
}
