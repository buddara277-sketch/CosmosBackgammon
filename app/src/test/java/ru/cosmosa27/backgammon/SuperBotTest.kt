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

    @Test
    fun superBotSearchTraversesChanceOutcomesAndCompleteReplies() {
        val position = Position.initial()
        val dice = listOf(3, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)

        SuperBot.chooseMove(position, Side.BLACK, dice, 0, false, legal)

        val stats = SuperBot.lastStats
        assertTrue("Search must visit future dice outcomes", stats.chanceOutcomes > 0)
        assertTrue("Search must enumerate complete legal replies", stats.replyPaths > 0)
        assertTrue("Search must evaluate at least one node", stats.nodes > 0)
    }

    @Test
    fun superBotEnumeratesCompleteDoubleSequences() {
        val position = Position.initial()
        val dice = listOf(4, 4, 4, 4)
        val paths = Rules.legalMovePaths(position, Side.WHITE, dice, 0, true)
        val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()

        assertTrue("Double roll should have legal full sequences", paths.isNotEmpty())
        assertTrue("Every maximal opening double sequence should use four dice", paths.all { it.size == 4 })

        val chosen = SuperBot.chooseMove(
            position, Side.WHITE, dice, 0, true, legalFirstMoves
        )

        assertTrue(chosen in legalFirstMoves)
        assertEquals(paths.size, SuperBot.lastStats.rootPathCount)
    }


    @Test
    fun superBotPenalizesLeavingCheckersInStartingQuarterWhenOpponentHasBuiltHomeBoard() {
        val exposed = MutableList(24) { 0 }
        exposed[0] = 1
        exposed[20] = 14
        for (point in 6..11) exposed[point] = -if (point == 6) 10 else 1
        val saferBoard = exposed.toMutableList()
        saferBoard[0] = 0
        saferBoard[12] = 1
        val exposedPosition = Position(exposed)
        val saferPosition = Position(saferBoard)

        val exposedRisk = SuperBot.coxThreatForTesting(exposedPosition, Side.WHITE)
        val saferRisk = SuperBot.coxThreatForTesting(saferPosition, Side.WHITE)

        assertTrue(
            "A checker stranded in the starting quarter must create cox risk",
            exposedRisk > 0.0
        )
        assertEquals(0.0, saferRisk, 0.0)
    }

    @Test
    fun superBotValuesADistributedDefensiveHomeBoardOverAHeavyStack() {
        val distributed = MutableList(24) { 0 }
        for (point in 18..23) distributed[point] = 2
        distributed[12] = -15

        val stacked = MutableList(24) { 0 }
        stacked[23] = 12
        stacked[17] = 3
        stacked[12] = -15

        val distributedScore = SuperBot.evaluatePosition(Position(distributed), Side.WHITE)
        val stackedScore = SuperBot.evaluatePosition(Position(stacked), Side.WHITE)

        assertTrue(
            "A six-point home structure should score above a concentrated stack",
            distributedScore > stackedScore
        )
    }

}
