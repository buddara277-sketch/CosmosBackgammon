package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class Orion128MoveSignTest {

    @Test
    fun levelSixChoosesMoveWithBestValueForOrionsOwnSide() {
        val snapshotFile = File("app/src/main/assets/orion128.txt")
        require(snapshotFile.isFile && snapshotFile.length() > 0L) {
            "Frozen Orion128 asset is missing: ${snapshotFile.absolutePath}"
        }
        val evaluator = NeuralPositionEvaluator.deserialize(
            snapshotFile.readText(Charsets.UTF_8)
        )
        require(evaluator.hiddenSize() == 128) {
            "Expected the frozen 128-unit Orion model"
        }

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

        var expectedMove = legalFirstMoves.first()
        var expectedScore = Double.NEGATIVE_INFINITY
        for (move in legalFirstMoves) {
            val next = Rules.apply(position, Side.WHITE, move)
            val score = when {
                next.off(Side.WHITE) >= 15 -> 2.0
                next.off(Side.BLACK) >= 15 -> -2.0
                else -> -evaluator.diagnosticValue(next, Side.BLACK)
            }
            if (score > expectedScore) {
                expectedScore = score
                expectedMove = move
            }
        }

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            val actualMove = Bot.chooseMove(
                position = position,
                side = Side.WHITE,
                moves = legalFirstMoves,
                dice = dice,
                headMoves = 0,
                difficulty = 6,
                allowTwoFromHead = false
            )
            assertEquals(
                "Level 6 must maximize White's value, not accidentally minimize it",
                expectedMove,
                actualMove
            )

            val clampedMove = Bot.chooseMove(
                position = position,
                side = Side.WHITE,
                moves = legalFirstMoves,
                dice = dice,
                headMoves = 0,
                difficulty = 99,
                allowTwoFromHead = false
            )
            assertEquals("Difficulty above 6 must clamp to level 6", actualMove, clampedMove)
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }
}
