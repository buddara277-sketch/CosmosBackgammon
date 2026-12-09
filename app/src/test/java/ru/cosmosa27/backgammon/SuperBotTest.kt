package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SuperBotTest {

    @Test
    fun superBotReturnsOnlyAProductionRulesMoveForBothSidesAndDoubles() {
        val position = Position.initial()
        val cases = listOf(
            Triple(Side.WHITE, listOf(2, 5), false),
            Triple(Side.BLACK, listOf(3, 6), false),
            Triple(Side.BLACK, listOf(4, 4, 4, 4), false),
            Triple(Side.WHITE, listOf(4, 4, 4, 4), true)
        )

        for ((side, dice, allowTwoFromHead) in cases) {
            val legal = Rules.legalMoves(position, side, dice, 0, allowTwoFromHead)
            assertTrue("Rules must produce legal moves for $side / $dice", legal.isNotEmpty())
            val chosen = SuperBot.chooseMove(
                position, side, dice, 0, allowTwoFromHead, legal
            )
            assertTrue("SuperBot returned a move outside Rules: $chosen", chosen in legal)
        }
    }

    @Test
    fun superBotEnumeratesEveryCompleteRootSequenceFromRules() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val paths = Rules.legalMovePaths(position, Side.BLACK, dice, 0)
        val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()

        val chosen = SuperBot.chooseMove(
            position, Side.BLACK, dice, 0, false, legalFirstMoves
        )

        assertTrue(chosen in legalFirstMoves)
        assertEquals(
            "SuperBot must receive every complete legal root sequence, not a beam subset",
            paths.count { it.isNotEmpty() },
            SuperBot.lastStats.rootPathCount
        )
        assertTrue(SuperBot.lastStats.uniqueRootStates > 0)
        assertTrue(SuperBot.lastStats.uniqueRootStates <= SuperBot.lastStats.rootPathCount)
    }

    @Test
    fun superBotTakesAnImmediateWinningBearOff() {
        val board = MutableList(24) { 0 }
        board[12] = -15
        board[23] = 1
        val position = Position(board, whiteOff = 14)
        val dice = listOf(1, 2)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, 0)
        assertTrue(legal.any { it.from == 23 && it.to == -1 })

        val chosen = SuperBot.chooseMove(position, Side.WHITE, dice, 0, false, legal)

        assertEquals(-1, chosen.to)
    }

    @Test
    fun superBotIsDeterministicForTheSamePositionAndRoll() {
        val position = Position.initial()
        val dice = listOf(3, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)

        val first = SuperBot.chooseMove(position, Side.BLACK, dice, 0, false, legal)
        val second = SuperBot.chooseMove(position, Side.BLACK, dice, 0, false, legal)

        assertEquals(first, second)
    }
}
