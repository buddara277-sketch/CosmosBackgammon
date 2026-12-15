package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Separate paired tournament: newly depth-2-trained V5 against the frozen original V5, both searching at depth 2. */
class Neural128V5Depth2TournamentTest {
    @Test
    fun comparesNewV5AgainstFrozenOldV5AtDepth2() {
        val games = System.getProperty("cosmos.neural128.v5depth2.matchGames")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.neural128.v5depth2.matchGames to 100 to run the separate tournament", games > 0)
        require(games == 4) { "Each resumable head-to-head shard is fixed at 4 paired games" }

        val newPath = System.getProperty("cosmos.neural128.v5depth2.newSnapshot")
            ?: error("New V5 depth-2 checkpoint path is required")
        val oldPath = System.getProperty("cosmos.neural128.v5depth2.oldSnapshot")
            ?: error("Frozen original V5 checkpoint path is required")
        val newFile = File(newPath)
        val oldFile = File(oldPath)
        assertTrue("New depth-2 V5 checkpoint is missing", newFile.isFile)
        assertTrue("Original frozen V5 checkpoint is missing", oldFile.isFile)
        val newSnapshot = newFile.readText().trim()
        val oldSnapshot = oldFile.readText().trim()
        assertTrue(
            "New candidate must contain all 12 strategic inputs",
            newSnapshot.startsWith("COSMOS_NARDE_MLP_V3_STRATEGIC\n206,128,128,1") ||
                newSnapshot.startsWith("COSMOS_NARDE_MLP_V4_STRATEGIC\n206,128,128,1")
        )
        assertTrue("Frozen V5 champion must remain the original 194-input checkpoint", oldSnapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI\n194,128,128,1"))
        assertEquals(newSnapshot, NeuralValueNetworkV2.deserialize(newSnapshot).serialize().trim())
        assertEquals(oldSnapshot, NeuralValueNetworkV2.deserialize(oldSnapshot).serialize().trim())

        val seed = System.getProperty("cosmos.neural128.v5depth2.matchSeed")?.toIntOrNull() ?: 20261221
        val shard = System.getProperty("cosmos.neural128.v5depth2.matchShard")?.toIntOrNull()
            ?: System.getenv("COSMOS_MATCH_SHARD")?.toIntOrNull()
            ?: error("Explicit match shard index is required; refusing to write a default shard report")
        require(shard in 0..24) { "Shard index must be between 0 and 24" }
        val maxTurns = System.getProperty("cosmos.neural128.v5depth2.matchMaxTurns")?.toIntOrNull() ?: 700
        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = newSnapshot,
            championSnapshot = oldSnapshot,
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            searchDepth = 2
        )
        assertEquals("All games in this paired shard must complete", games, match.completedGames)

        val report = buildString {
            appendLine("V5 DEPTH-2 NEW CHECKPOINT vs FROZEN V5 OLD CHECKPOINT")
            appendLine("purpose=bounded_paired_head_to_head_shard")
            appendLine("shard=$shard")
            appendLine("championPromotionAuthorized=false")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("newV5Wins=${match.candidateWins}")
            appendLine("oldV5Wins=${match.orionWins}")
            appendLine("newV5WinRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("wilsonLowerAbove50=${match.qualifiesAsChampion}")
            appendLine("newV5WhiteWins=${match.candidateWhiteWins}")
            appendLine("newV5BlackWins=${match.candidateBlackWins}")
            appendLine("pairsOneToOne=${match.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("searchDepth=2")
            appendLine("sameSearchForBoth=true")
            appendLine("seedBase=$seed")
            appendLine("maxTurns=$maxTurns")
            appendLine("averageTurns=${match.averageTurns}")
        }
        val directory = File("build/neural-training-128")
        directory.mkdirs()
        File(directory, "v5-depth2-new-vs-old-shard-${shard}.txt").writeText(report)
        println(report)
    }
}
