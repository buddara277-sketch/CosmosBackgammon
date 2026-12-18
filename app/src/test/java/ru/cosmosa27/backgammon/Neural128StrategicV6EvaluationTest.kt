package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Separate, independently time-boxed paired evaluation of the frozen-core strategic candidate. */
class Neural128StrategicV6EvaluationTest {
    @Test
    fun evaluatesSavedStrategicCandidateAgainstFrozenV5() {
        val directory = File("build/neural-training-128")
        val candidateFile = File(directory, "cosmos-narde-mlp-v6-strategic-latest.txt")
        val championFile = File(directory, "cosmos-narde-mlp-v5-latest.txt")
        assertTrue("Saved strategic V6 candidate is missing", candidateFile.isFile)
        assertTrue("Frozen V5 checkpoint is missing", championFile.isFile)

        val candidateSnapshot = candidateFile.readText().trim()
        val championSnapshot = championFile.readText().trim()
        val candidate = NeuralValueNetworkV2.deserialize(candidateSnapshot)
        val champion = NeuralValueNetworkV2.deserialize(championSnapshot)
        assertEquals(NeuralValueNetworkV2.STRATEGIC_INPUTS, candidate.inputFeatureCount)
        assertEquals(NeuralValueNetworkV2.INPUTS, champion.inputFeatureCount)
        assertTrue("Candidate must preserve the complete frozen V5 core and Adam state",
            candidate.frozenCoreMatches(champion))

        val games = System.getProperty("cosmos.neural128.strategic.matchGames")?.toIntOrNull() ?: 50
        val seed = System.getProperty("cosmos.neural128.strategic.matchSeed")?.toIntOrNull() ?: 20261219
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val searchDepth = System.getProperty("cosmos.neural128.strategic.matchSearchDepth")?.toIntOrNull() ?: 2
        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = candidateSnapshot,
            championSnapshot = championSnapshot,
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            searchDepth = searchDepth
        )
        val report = buildString {
            appendLine("STRATEGIC V6 (206 INPUTS) vs FROZEN V5 (194 INPUTS)")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("strategicV6Wins=${match.candidateWins}")
            appendLine("frozenV5Wins=${match.orionWins}")
            appendLine("winRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("qualifiesAsChampion=${match.qualifiesAsChampion}")
            appendLine("averageTurns=${match.averageTurns}")
            appendLine("candidateWhiteWins=${match.candidateWhiteWins}")
            appendLine("candidateBlackWins=${match.candidateBlackWins}")
            appendLine("pairsOneToOne=${match.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("seed=$seed")
            appendLine("searchDepth=$searchDepth")
            appendLine("maxTurns=$maxTurns")
        }
        File(directory, "strategic-v6-vs-v5-screening-report.txt").writeText(report)
        println(report)
        assertEquals("All paired strategic V6/V5 screening games must finish", games, match.completedGames)
    }
}
