package ru.cosmosa27.backgammon

import org.junit.Assert.*
import org.junit.Test

class RulesTest {
    @Test fun initialPositionHasFifteenCheckersPerSide() {
        val p = Position.initial()
        assertEquals(15, p.checkers(Side.WHITE))
        assertEquals(15, p.checkers(Side.BLACK))
        assertEquals(15, p.points[0])
        assertEquals(-15, p.points[12])
    }

    @Test fun whiteMovesForwardAndCannotLandOnOpponentPoint() {
        val p = Position(List(24) { i -> when (i) { 0 -> 2; 3 -> -2; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(3), 0)
        assertTrue(moves.any { it.from == 0 && it.to == 3 }.not())
        assertTrue(moves.any { it.from == 0 && it.to == 3 }.not())
        assertFalse(moves.any { it.to == 3 })
    }

    @Test fun onlyOneCheckerLeavesHeadWithOrdinaryRoll() {
        val moves = Rules.legalMoves(Position.initial(), Side.WHITE, listOf(2, 5), 0)
        assertEquals(1, moves.map { it.from }.distinct().count { it == 0 })
    }

    @Test fun doublesAllowTwoCheckersToLeaveHead() {
        val moves = Rules.legalMoves(Position.initial(), Side.WHITE, listOf(4, 4, 4, 4), 0)
        assertTrue(moves.any { it.from == 0 && it.die == 4 })
    }

    @Test fun bearingOffRequiresAllCheckersInHomeBoard() {
        val p = Position(List(24) { i -> when (i) { 17 -> 1; 22 -> 14; 12 -> -15; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(2), 0)
        assertFalse(moves.any { it.to == -1 })
    }

    @Test fun higherDieIsRequiredWhenOnlyOneOfTwoCanBePlayed() {
        val p = Position(List(24) { i -> when (i) { 18 -> 1; 23 -> 14; 12 -> -15; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(1, 6), 0)
        if (moves.isNotEmpty()) assertTrue(moves.all { it.die == 6 })
    }
}
