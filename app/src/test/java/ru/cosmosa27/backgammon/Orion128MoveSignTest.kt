package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class Orion128MoveSignTest {

    private fun loadOrion(): NeuralPositionEvaluator {
        val snapshotFile = findRepositoryFile("app/src/main/assets/orion128.txt")
        require(snapshotFile.length() > 0L) {
            "Frozen Orion128 asset is empty: ${snapshotFile.absolutePath}"
        }
        val evaluator = NeuralPositionEvaluator.deserialize(
            snapshotFile.readText(Charsets.UTF_8)
        )
        require(evaluator.hiddenSize() == 128) {
            "Expected the frozen 128-unit Orion model"
        }
        return evaluator
    }

    @Test
    fun levelSixChoosesMoveWithBestValueForOrionsOwnSideAndClampsDifficulty() {
        val evaluator = loadOrion()
        val position = Position.initial()
        val dice = listOf(6, 1)
        val legalFirstMoves = Rules.legalMovePaths(
            position = position,
            side = Side.WHITE,
            dice = dice,
            headMoves = 0,
            allowTwoFromHead = false
        ).mapNotNull { it.firstOrNull() }.distinct()
        require(legalFirstMoves.isNotEmpty()) { "Expected legal opening moves" }

        val expectedMove = legalFirstMoves.maxBy { move ->
            val next = Rules.apply(position, Side.WHITE, move)
            when {
                next.off(Side.WHITE) >= 15 -> 2.0
                next.off(Side.BLACK) >= 15 -> -2.0
                else -> -evaluator.diagnosticValue(next, Side.BLACK)
            }
        }

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            val actualMove = Bot.chooseMove(
                position, Side.WHITE, legalFirstMoves, dice,
                headMoves = 0, difficulty = 6, allowTwoFromHead = false
            )
            assertEquals(
                "Level 6 must maximize White's value, not accidentally minimize it",
                expectedMove,
                actualMove
            )

            val clampedMove = Bot.chooseMove(
                position, Side.WHITE, legalFirstMoves, dice,
                headMoves = 0, difficulty = 99, allowTwoFromHead = false
            )
            assertEquals("Difficulty above 6 must clamp to level 6", actualMove, clampedMove)
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

    @Test
    fun terminalPositionsHaveCorrectPositiveAndNegativeSigns() {
        val evaluator = loadOrion()
        val whiteWon = Position(
            points = List(24) { if (it == 12) -15 else 0 },
            whiteOff = 15
        )
        val blackWon = Position(
            points = List(24) { if (it == 0) 15 else 0 },
            blackOff = 15
        )

        assertEquals(1.0, evaluator.diagnosticValue(whiteWon, Side.WHITE), 0.0)
        assertEquals(-1.0, evaluator.diagnosticValue(whiteWon, Side.BLACK), 0.0)
        assertEquals(-1.0, evaluator.diagnosticValue(blackWon, Side.WHITE), 0.0)
        assertEquals(1.0, evaluator.diagnosticValue(blackWon, Side.BLACK), 0.0)
    }

    @Test
    fun spreadPositionEncodingAndEvaluationStayFiniteAndBounded() {
        val evaluator = loadOrion()
        val spread = Position(
            points = List(24) { point ->
                when (point) {
                    18, 19, 20 -> 3
                    21, 22, 23 -> 2
                    6, 7, 8 -> -3
                    9, 10, 11 -> -2
                    else -> 0
                }
            }
        )

        for (side in Side.values()) {
            val features = evaluator.encodePosition(spread, side)
            assertEquals(NeuralPositionEvaluator.INPUTS, features.size)
            assertTrue("Encoded features must be finite", features.all { it.isFinite() })
            val value = evaluator.diagnosticValue(spread, side)
            assertTrue("Spread evaluation must be finite", value.isFinite())
            assertTrue("Spread evaluation must stay in [-1, 1]", value in -1.0..1.0)
        }
    }

    @Test
    fun levelSixFallsBackToExpertWhenNeuralModelIsUnavailable() {
        NeuralModelProvider.injectForTesting(null)
        val position = Position.initial()
        val dice = listOf(6, 1)
        val legalFirstMoves = Rules.legalMovePaths(
            position, Side.WHITE, dice, headMoves = 0, allowTwoFromHead = false
        ).mapNotNull { it.firstOrNull() }.distinct()
        assertTrue("Expected legal opening moves", legalFirstMoves.isNotEmpty())

        val selected = Bot.chooseMove(
            position, Side.WHITE, legalFirstMoves, dice,
            headMoves = 0, difficulty = 6, allowTwoFromHead = false
        )
        assertTrue("Expert fallback must return a legal move", selected in legalFirstMoves)
    }

    private fun findRepositoryFile(relativePath: String): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            val candidate = File(current, relativePath)
            if (candidate.isFile) return candidate
            current = current.parentFile
        }
        error("Repository file not found from working directory: $relativePath")
    }
}
