package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Preregistered sequential comparison: identical V5 weights, depth 2 vs depth 1. */
class Neural128Depth2ComparisonTest {
    @Test
    fun comparesDepth2AgainstDepth1WithSameV5Weights() {
        val games = System.getProperty("cosmos.neural128.depth2.games")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.neural128.depth2.games=400 to run the depth comparison", games > 0)
        assertEquals(400, games)

        val path = System.getProperty("cosmos.neural128.depth2.snapshot")
            ?: error("V5 checkpoint path is required")
        val snapshot = File(path).readText().trim()
        val restored = NeuralValueNetworkV2.deserialize(snapshot)
        assertEquals("V5 checkpoint round-trip must preserve weights and optimizer state",
            snapshot, restored.serialize().trim())

        val seed = System.getProperty("cosmos.neural128.depth2.seed")?.toIntOrNull() ?: 20261217
        val maxTurns = System.getProperty("cosmos.neural128.depth2.maxTurns")?.toIntOrNull() ?: 700
        val interim = NeuralDepthComparisonTournament.run(snapshot, 400, seed, maxTurns)
        assertEquals("All 400 interim games must finish", 400, interim.completed)
        val interimLower = PairedTournament.wilsonLowerBound(interim.depth2Wins, interim.completed)
        val crownedAtInterim = interim.depth2Wins >= 234 && interimLower > 0.5

        var totalGames = interim.completed
        var totalWins = interim.depth2Wins
        var totalDepth1Wins = interim.depth1Wins
        var whiteWins = interim.depth2WhiteWins
        var blackWins = interim.depth2BlackWins
        var tiedPairs = interim.tiedPairs
        var decisivePairs = interim.decisivePairs
        var totalTurns = interim.averageTurns * interim.completed
        var topUpGames = 0

        if (!crownedAtInterim) {
            val topUp = NeuralDepthComparisonTournament.run(
                snapshot, 800, seed, maxTurns, pairOffset = 200
            )
            assertEquals("All 800 fresh top-up games must finish", 800, topUp.completed)
            topUpGames = topUp.completed
            totalGames += topUp.completed
            totalWins += topUp.depth2Wins
            totalDepth1Wins += topUp.depth1Wins
            whiteWins += topUp.depth2WhiteWins
            blackWins += topUp.depth2BlackWins
            tiedPairs += topUp.tiedPairs
            decisivePairs += topUp.decisivePairs
            totalTurns += topUp.averageTurns * topUp.completed
        }

        val lower = PairedTournament.wilsonLowerBound(totalWins, totalGames)
        val crowned = crownedAtInterim || (totalGames == 1200 && totalWins >= 635 && lower > 0.5)
        val report = buildString {
            appendLine("V5 IDENTICAL WEIGHTS — DEPTH 2 CHALLENGER vs DEPTH 1 BASELINE")
            appendLine("checkpoint=V5")
            appendLine("architecture=194-128-128-1")
            appendLine("interimGames=400")
            appendLine("interimDepth2Wins=${interim.depth2Wins}")
            appendLine("interimDepth1Wins=${interim.depth1Wins}")
            appendLine("interimWinRate=${interim.depth2Wins.toDouble() / interim.completed}")
            appendLine("interimWilsonLower95=$interimLower")
            appendLine("interimThreshold=234/400")
            appendLine("crownedAtInterim=$crownedAtInterim")
            appendLine("topUpGames=$topUpGames")
            appendLine("totalGames=$totalGames")
            appendLine("depth2Wins=$totalWins")
            appendLine("depth1Wins=$totalDepth1Wins")
            appendLine("depth2WinRate=${totalWins.toDouble() / totalGames}")
            appendLine("wilsonLower95=$lower")
            appendLine("finalThreshold=635/1200")
            appendLine("champion=$crowned")
            appendLine("depth2WhiteWins=$whiteWins")
            appendLine("depth2BlackWins=$blackWins")
            appendLine("pairsOneToOne=$tiedPairs")
            appendLine("pairsTwoToZeroOrZeroToTwo=$decisivePairs")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("searchRandomness=false")
            appendLine("sameCheckpointForBoth=true")
            appendLine("seedBase=$seed")
            appendLine("maxTurns=$maxTurns")
            appendLine("averageTurns=${totalTurns / totalGames}")
        }
        val directory = File("build/neural-training-128")
        directory.mkdirs()
        File(directory, "v5-depth2-vs-depth1-report.txt").writeText(report)
        println(report)
        assertTrue("Sequential comparison must end at 400 or 1200 games", totalGames == 400 || totalGames == 1200)
    }
}
