package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Adds 800 fresh paired/color-swapped games to the archived 400-game V6/V5 result. */
class Neural128V6TopUpTest {
    @Test
    fun adds800FreshGamesAndAppliesThePreregistered640Of1200Threshold() {
        val games = System.getProperty("cosmos.neural128.v6topup.games")?.toIntOrNull() ?: 0
        assumeTrue("Set v6topup.games=800 to run the V6/V5 confirmation", games > 0)
        require(games == 800) { "The preregistered top-up is exactly 800 games" }

        val directory = File("build/neural-training-128")
        val v5File = File(directory, "cosmos-narde-mlp-v5-latest.txt")
        val v6File = File(directory, "cosmos-narde-mlp-v6-latest.txt")
        val firstReportFile = File(directory, "v6-vs-v5-400-game-report.txt")
        assertTrue("V5 champion checkpoint is missing", v5File.isFile)
        assertTrue("V6 challenger checkpoint is missing", v6File.isFile)
        assertTrue("Archived initial 400-game report is missing", firstReportFile.isFile)

        val v5 = v5File.readText().trim()
        val v6 = v6File.readText().trim()
        val firstReport = firstReportFile.readText()
        fun field(source: String, key: String): Int =
            Regex("(?m)^" + Regex.escape(key) + "=(\\d+)$").find(source)?.groupValues?.get(1)?.toInt()
                ?: error("Missing integer field $key in archived V6/V5 report")

        val firstGames = field(firstReport, "games")
        val firstCompleted = field(firstReport, "completed")
        val firstV6Wins = field(firstReport, "v6Wins")
        val firstV5Wins = field(firstReport, "v5Wins")
        assertEquals(400, firstGames)
        assertEquals(400, firstCompleted)
        assertEquals(215, firstV6Wins)
        assertEquals(185, firstV5Wins)

        val seed = System.getProperty("cosmos.neural128.v6topup.seed")?.toIntOrNull() ?: 20261216
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val topUp = PairedTournament.runAgainstV2(
            candidateSnapshot = v6,
            championSnapshot = v5,
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        assertEquals("All 800 new paired games must finish", 800, topUp.completedGames)

        val totalGames = firstCompleted + topUp.completedGames
        val totalV6Wins = firstV6Wins + topUp.candidateWins
        val totalV5Wins = firstV5Wins + topUp.orionWins
        val totalLower = PairedTournament.wilsonLowerBound(totalV6Wins, totalGames)
        val crowned = totalV6Wins >= 640 && totalLower > 0.5
        val report = buildString {
            appendLine("V6 CHALLENGER vs V5 CHAMPION — 800-GAME FRESH-SEED TOP-UP")
            appendLine("initialGames=$firstGames")
            appendLine("initialV6Wins=$firstV6Wins")
            appendLine("initialV5Wins=$firstV5Wins")
            appendLine("topUpGames=${topUp.games}")
            appendLine("topUpCompleted=${topUp.completedGames}")
            appendLine("topUpV6Wins=${topUp.candidateWins}")
            appendLine("topUpV5Wins=${topUp.orionWins}")
            appendLine("topUpWinRate=${topUp.winRate}")
            appendLine("topUpWilsonLower95=${topUp.confidenceLower95}")
            appendLine("totalGames=$totalGames")
            appendLine("totalV6Wins=$totalV6Wins")
            appendLine("totalV5Wins=$totalV5Wins")
            appendLine("totalV6WinRate=${totalV6Wins.toDouble() / totalGames}")
            appendLine("totalWilsonLower95=$totalLower")
            appendLine("preregisteredThreshold=640/1200")
            appendLine("champion=$crowned")
            appendLine("topUpV6WhiteWins=${topUp.candidateWhiteWins}")
            appendLine("topUpV6BlackWins=${topUp.candidateBlackWins}")
            appendLine("topUpPairsOneToOne=${topUp.tiedPairs}")
            appendLine("topUpPairsTwoToZeroOrZeroToTwo=${topUp.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("newSeedBase=$seed")
            appendLine("maxTurns=$maxTurns")
        }
        File(directory, "v6-v5-1200-game-confirmation-report.txt").writeText(report)
        println(report)
    }
}
