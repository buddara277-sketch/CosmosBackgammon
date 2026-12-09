package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Orion128FullTurnSearchTest {

    private fun loadOrion(): NeuralPositionEvaluator {
        val file = Orion128MoveSignTest::class.java
            .getResourceAsStream("/orion128.txt")
        if (file != null) {
            return file.bufferedReader().use {
                NeuralPositionEvaluator.deserialize(it.readText())
            }
        }
        val candidates = listOf(
            java.io.File("app/src/main/assets/orion128.txt"),
            java.io.File("../app/src/main/assets/orion128.txt")
        )
        val snapshot = candidates.firstOrNull { it.isFile }
            ?: error("Cannot locate app/src/main/assets/orion128.txt")
        return NeuralPositionEvaluator.deserialize(snapshot.readText(Charsets.UTF_8))
    }

    private fun towerPosition(): Position {
        val board = MutableList(24) { 0 }
        board[22] = 14
        board[19] = 1
        board[12] = -15
        return Position(board)
    }

    private fun scorePath(
        evaluator: NeuralPositionEvaluator,
        position: Position,
        side: Side,
        path: List<Move>
    ): Double {
        val leaf = path.fold(position) { current, move -> Rules.apply(current, side, move) }
        return when {
            leaf.off(side) >= 15 -> 2.0
            leaf.off(side.opponent()) >= 15 -> -2.0
            else -> -evaluator.diagnosticValue(leaf, side.opponent())
        }
    }

    @Test
    fun levelSixChoosesFirstMoveOfBestCompletePathAndRespectsLegalMovesContract() {
        val evaluator = loadOrion()
        val position = towerPosition()
        val dice = listOf(3, 5)
        val paths = Rules.legalMovePaths(position, Side.WHITE, dice, headMoves = 0)
        val legalFirstMoves = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)

        assertTrue("Fixture must contain competing maximal paths", paths.size >= 2)
        assertEquals(
            paths.mapNotNull { it.firstOrNull() }.toSet(),
            legalFirstMoves.toSet()
        )

        val expectedPath = paths.reduce { best, candidate ->
            if (scorePath(evaluator, position, Side.WHITE, candidate) >
                scorePath(evaluator, position, Side.WHITE, best)) candidate else best
        }

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            System.clearProperty("cosmos.orion.search")
            val actual = Bot.chooseMove(
                position, Side.WHITE, legalFirstMoves, dice,
                headMoves = 0, difficulty = 6
            )
            assertEquals(expectedPath.first(), actual)
            assertTrue("Orion must return a legal first move", actual in legalFirstMoves)
        } finally {
            NeuralModelProvider.injectForTesting(null)
            System.clearProperty("cosmos.orion.search")
        }
    }

    @Test
    fun greedyOnePlyRemainsAvailableForControlledAbComparison() {
        val evaluator = loadOrion()
        val position = towerPosition()
        val dice = listOf(3, 5)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)
        val expected = legal.maxBy { move ->
            val next = Rules.apply(position, Side.WHITE, move)
            when {
                next.off(Side.WHITE) >= 15 -> 2.0
                next.off(Side.BLACK) >= 15 -> -2.0
                else -> -evaluator.diagnosticValue(next, Side.BLACK)
            }
        }

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            System.setProperty("cosmos.orion.search", "greedy")
            val actual = Bot.chooseMove(
                position, Side.WHITE, legal, dice,
                headMoves = 0, difficulty = 6
            )
            assertEquals(expected, actual)
        } finally {
            NeuralModelProvider.injectForTesting(null)
            System.clearProperty("cosmos.orion.search")
        }
    }

    @Test
    fun fullTurnSearchIsDeterministicForIdenticalInput() {
        val evaluator = loadOrion()
        val position = Position.initial()
        val dice = listOf(6, 1)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, headMoves = 0)

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            System.clearProperty("cosmos.orion.search")
            val first = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, 6)
            val second = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, 6)
            assertEquals(first, second)
            assertTrue(first in legal)
        } finally {
            NeuralModelProvider.injectForTesting(null)
            System.clearProperty("cosmos.orion.search")
        }
    }

    @Test
    fun doubleSixFullTurnSearchStaysWithinMeasuredUnitTestBudget() {
        val evaluator = loadOrion()
        // Dense, legal 15-checker spread creates substantially more alternatives
        // than the opening position while avoiding an already-completed bear-off.
        val board = MutableList(24) { 0 }
        for (point in 0..14) board[point] = 1
        board[15] = -15
        val position = Position(board)
        val dice = listOf(6, 6, 6, 6)
        val paths = Rules.legalMovePaths(position, Side.WHITE, dice, headMoves = 0)
        val legal = paths.mapNotNull { it.firstOrNull() }.distinct()
        assertTrue("Stress fixture must produce legal complete-turn paths", paths.isNotEmpty())

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            System.clearProperty("cosmos.orion.search")
            val started = System.nanoTime()
            val chosen = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, 6)
            val elapsedMs = (System.nanoTime() - started) / 1_000_000
            println("PERF Orion128 full-turn double-six paths=${paths.size} elapsedMs=$elapsedMs")
            assertTrue("Double-six search exceeded 2500 ms: paths=${paths.size}, elapsedMs=$elapsedMs",
                elapsedMs < 2500)
            assertTrue(chosen in legal)
        } finally {
            NeuralModelProvider.injectForTesting(null)
            System.clearProperty("cosmos.orion.search")
        }
    }
}
