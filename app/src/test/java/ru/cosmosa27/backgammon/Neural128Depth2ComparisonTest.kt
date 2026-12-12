package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Short screening only: same frozen V5 weights, depth 2 versus depth 1.
 * This small sample is for runtime and directional signal, not statistical confirmation.
 */
class Neural128Depth2ComparisonTest {
    @Test
    fun screensDepth2AgainstDepth1WithSameV5Weights() {
        val games = System.getProperty("cosmos.neural128.depth2.games")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.neural128.depth2.games to an even value from 2 to 12", games > 0)
        require(games in 2..12 && games % 2 == 0) { "Screening is limited to 2..12 even games" }

        val path = System.getProperty("cosmos.neural128.depth2.snapshot")
            ?: error("V5 checkpoint path is required")
        val snapshot = File(path).readText().trim()
        val restored = NeuralValueNetworkV2.deserialize(snapshot)
        assertEquals(
            "V5 checkpoint round-trip must preserve weights and optimizer state",
            snapshot,
            restored.serialize().trim()
        )

        val seed = System.getProperty("cosmos.neural128.depth2.seed")?.toIntOrNull() ?: 20261217
        val maxTurns = System.getProperty("cosmos.neural128.depth2.maxTurns")?.toIntOrNull() ?: 700
        val result = NeuralDepthComparisonTournament.run(snapshot, games, seed, maxTurns)
        assertEquals("All screening games must finish", games, result.completed)

        val report = buildString {
            appendLine("V5 IDENTICAL WEIGHTS — SHORT DEPTH 2 vs DEPTH 1 SCREENING")
            appendLine("purpose=runtime_and_directional_screening_only")
            appendLine("notStatisticalConfirmation=true")
            appendLine("checkpoint=V5")
            appendLine("architecture=194-128-128-1")
            appendLine("games=$games")
            appendLine("depth2Wins=${result.depth2Wins}")
            appendLine("depth1Wins=${result.depth1Wins}")
            appendLine("depth2WinRate=${result.depth2Wins.toDouble() / result.completed}")
            appendLine("depth2WhiteWins=${result.depth2WhiteWins}")
            appendLine("depth2BlackWins=${result.depth2BlackWins}")
            appendLine("pairsOneToOne=${result.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${result.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("searchRandomness=false")
            appendLine("sameCheckpointForBoth=true")
            appendLine("seedBase=$seed")
            appendLine("maxTurns=$maxTurns")
            appendLine("averageTurns=${result.averageTurns}")
        }
        val directory = File("build/neural-training-128")
        directory.mkdirs()
        File(directory, "v5-depth2-vs-depth1-report.txt").writeText(report)
        println(report)
    }
}
