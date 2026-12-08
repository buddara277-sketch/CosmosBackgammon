package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Test

class Bot5ProTest {
    @Test
    fun keepsTheFixedFortyThirtyTwentyTenStrategyContract() {
        assertTrue(Bot5ProSearch.PROGRESS_WEIGHT == 40.0)
        assertTrue(Bot5ProSearch.COVERAGE_WEIGHT == 30.0)
        assertTrue(Bot5ProSearch.BLOCKADE_WEIGHT == 20.0)
        assertTrue(Bot5ProSearch.SAFETY_WEIGHT == 10.0)
        assertTrue(
            Bot5ProSearch.PROGRESS_WEIGHT +
                Bot5ProSearch.COVERAGE_WEIGHT +
                Bot5ProSearch.BLOCKADE_WEIGHT +
                Bot5ProSearch.SAFETY_WEIGHT == 100.0
        )
    }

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

    @Test
    fun antiClusteringStronglyPrefersBroadBoardCoverage() {
        val piled = positionFromProgress(Side.WHITE, List(24) { if (it == 0) 15 else 0 })
        val spread = positionFromProgress(Side.WHITE, List(24) { if (it < 15) 1 else 0 })

        val piledScore = Bot5ProSearch.coverageScore(piled, Side.WHITE)
        val spreadScore = Bot5ProSearch.coverageScore(spread, Side.WHITE)

        assertTrue(
            "Bot5 Pro must strongly prefer distributed checkers over a single-point pile: " +
                "piled=$piledScore spread=$spreadScore",
            spreadScore > piledScore + 15.0
        )
    }

    @Test
    fun antiClusteringRewardsUsingAllFourRouteSectors() {
        val oneSector = positionFromProgress(
            Side.WHITE,
            List(24) { if (it in 0..5) 2 else 0 }.toMutableList().also { it[0] = 5 }
        )
        val allSectors = positionFromProgress(
            Side.WHITE,
            List(24) { if (it in listOf(0, 6, 12, 18, 1, 7, 13, 19, 2, 8, 14, 20, 3, 9, 15) ) 1 else 0 }
        )

        assertTrue(
            "Bot5 Pro must reward route-sector spread",
            Bot5ProSearch.coverageScore(allSectors, Side.WHITE) >
                Bot5ProSearch.coverageScore(oneSector, Side.WHITE)
        )
    }

    private fun positionFromProgress(side: Side, counts: List<Int>): Position {
        val points = MutableList(24) { 0 }
        for (progress in 0..23) {
            points[side.pointAt(progress)] = counts[progress] * side.sign
        }
        return Position(points)
    }
}
