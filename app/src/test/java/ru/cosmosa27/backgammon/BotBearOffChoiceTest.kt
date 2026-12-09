package ru.cosmosa27.backgammon

import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression coverage for bear-off candidate generation and bot selection.
 *
 * The same Rules.legalMoves() result is passed to every difficulty. Level 5
 * additionally rebuilds complete turn paths internally, then filters their
 * first moves against this supplied list.
 */
class BotBearOffChoiceTest {

    private fun spreadHomePosition(): Position {
        val board = MutableList(24) { 0 }
        // White home board: points 6,5,4,3,2,1. Total = 15 checkers.
        board[18] = 2
        board[19] = 2
        board[20] = 2
        board[21] = 3
        board[22] = 3
        board[23] = 3
        board[12] = -15
        return Position(board)
    }

    private fun homeTowerPosition(): Position {
        val board = MutableList(24) { 0 }
        // A 14-checker stack on point 2 and one checker on point 5.
        board[22] = 14
        board[19] = 1
        board[12] = -15
        return Position(board)
    }

    @Test
    fun spreadHomePositionExposesBothBearOffAndInternalMovesToEveryLevel() {
        val position = spreadHomePosition()
        val dice = listOf(3, 5)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)

        assertTrue("Rules must expose bear-off candidates", legal.any { it.to == -1 })
        assertTrue("Rules must also expose moves inside the home board",
            legal.any { it.to in 18..23 })

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(
                position, Side.WHITE, legal, dice, 0,
                difficulty = difficulty,
                random = Random(20261208)
            )
            assertTrue("Level $difficulty selected a move outside the common legal list",
                chosen in legal)
            if (difficulty >= 2) {
                assertEquals(
                    "Level $difficulty should prefer an available bear-off in the baseline position",
                    -1,
                    chosen.to
                )
            }
        }
    }

    @Test
    fun homeTowerPositionKeepsBothBearOffAndStackReliefCandidatesInLegalTurnPaths() {
        val position = homeTowerPosition()
        val dice = listOf(3, 5)
        val paths = Rules.legalMovePaths(position, Side.WHITE, dice, headMoves = 0)
        val firstMoves = paths.mapNotNull { it.firstOrNull() }.toSet()

        assertTrue("The five should allow bearing off from point 5",
            firstMoves.any { it.from == 19 && it.to == -1 && it.die == 5 })
        assertTrue("The three should allow an internal move from point 5 to point 2",
            firstMoves.any { it.from == 19 && it.to == 22 && it.die == 3 })
        assertTrue("The maximal paths must preserve both different orders",
            paths.any { it == listOf(
                Move(19, -1, 5),
                Move(22, -1, 3)
            ) })
        assertTrue("Moving inward first must leave only one bear-off in this roll",
            paths.any { it == listOf(
                Move(19, 22, 3),
                Move(22, -1, 5)
            ) })

        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)
        // API invariant: legalMoves() is defined as the distinct first moves of maximal legal paths.
        assertEquals(firstMoves, legal.toSet())

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(
                position, Side.WHITE, legal, dice, 0,
                difficulty = difficulty,
                random = Random(20261208)
            )
            assertTrue("Level $difficulty selected a move outside the common legal list",
                chosen in legal)
            if (difficulty >= 2) {
                assertEquals(
                    "Level $difficulty must choose the order-critical bear-off first",
                    -1,
                    chosen.to
                )
            }
        }
    }

    @Test
    fun levelOneIsRepeatableWhenTheRandomSeedIsFixed() {
        val position = spreadHomePosition()
        val dice = listOf(5, 3)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)

        val first = Bot.chooseMove(
            position, Side.WHITE, legal, dice, 0,
            difficulty = 1, random = Random(20261208)
        )
        val second = Bot.chooseMove(
            position, Side.WHITE, legal, dice, 0,
            difficulty = 1, random = Random(20261208)
        )

        assertEquals(first, second)
        assertTrue(first in legal)
    }

    @Test
    fun strategicLevelsUseTheSameFirstMoveCandidatesAndAreRepeatableOnTheBaseline() {
        val position = spreadHomePosition()
        val dice = listOf(5, 3)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)

        for (difficulty in 2..4) {
            val first = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, difficulty)
            val second = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, difficulty)
            assertEquals("Level $difficulty changed its choice on an identical input", first, second)
        }
    }
}
