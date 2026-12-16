package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Fixed V3 learning-curve evaluation against the frozen V2 champion.
 * Every checkpoint uses the same paired-seed sequence and color swap.
 */
class Neural128V3CheckpointCurveTest {
    @Test
    fun evaluatesFiveV3CheckpointsAgainstTheSameV2Opponent() {
        assumeTrue(
            "Skipped in the four-model APK build; run the dedicated training evaluation to execute this curve",
            System.getenv("COSMOS_SKIP_NEURAL128_CURVE") != "1"
        )
        val games = System.getProperty("cosmos.neural128.curve.games")?.toIntOrNull() ?: 250
        assumeTrue("Set curve.games=250 to run the tournament; zero is compile-only", games > 0)
        val seed = System.getProperty("cosmos.neural128.curve.seed")?.toIntOrNull() ?: 20261213
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val checkpoints = listOf(1000, 2500, 5000, 7500, 10000)
        require(games == 250) { "Pre-registered curve uses exactly 250 games per checkpoint" }

        val directory = File("build/neural-training-128")
        val v2File = File(directory, "cosmos-narde-mlp-v2-latest.txt")
        assertTrue("Frozen V2 champion checkpoint is missing: ${v2File.absolutePath}", v2File.isFile)
        val v2Snapshot = v2File.readText().trim()
        assertTrue("Opponent must be a native V2 checkpoint", v2Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

        val reports = mutableListOf<String>()
        for (checkpoint in checkpoints) {
            val modelFile = File(directory, "v3_${checkpoint}g.txt")
            assertTrue("V3 checkpoint is missing: ${modelFile.absolutePath}", modelFile.isFile)
            val snapshot = modelFile.readText().trim()
            assertTrue("Checkpoint $checkpoint must be a native V2-format model", snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

            val match = PairedTournament.runAgainstV2(
                candidateSnapshot = snapshot,
                championSnapshot = v2Snapshot,
                games = games,
                seed = seed,
                maxTurnsPerGame = maxTurns
            )
            assertEquals("All games must finish at checkpoint $checkpoint", games, match.completedGames)

            val report = buildString {
                appendLine("V3 CHECKPOINT $checkpoint GAMES vs FROZEN V2 CHAMPION")
                appendLine("checkpointGames=$checkpoint")
                appendLine("games=${match.games}")
                appendLine("completed=${match.completedGames}")
                appendLine("v3Wins=${match.candidateWins}")
                appendLine("v2Wins=${match.orionWins}")
                appendLine("winRate=${match.winRate}")
                appendLine("wilsonLower95=${match.confidenceLower95}")
                appendLine("champion=${match.qualifiesAsChampion}")
                appendLine("averageTurns=${match.averageTurns}")
                appendLine("v3WhiteWins=${match.candidateWhiteWins}")
                appendLine("v3BlackWins=${match.candidateBlackWins}")
                appendLine("pairsOneToOne=${match.tiedPairs}")
                appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
                appendLine("pairedSeeds=true")
                appendLine("colorSwap=true")
                appendLine("seed=$seed")
                appendLine("maxTurns=$maxTurns")
                appendLine("opponent=V2-final-fixed")
            }
            println(report)
            File(directory, "v3-curve-${checkpoint}g-vs-v2-report.txt").writeText(report)
            reports += report
        }

        val summary = buildString {
            appendLine("V3 FIXED CHECKPOINT LEARNING CURVE vs V2")
            appendLine("newCheckpoints=1000,2500,5000,7500,10000")
            appendLine("gamesPerCheckpoint=$games")
            appendLine("totalNewTournamentGames=${games * checkpoints.size}")
            appendLine("commonSeed=$seed")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("opponent=V2-final-fixed")
            appendLine("archivedFinalPoint=V3-10000g-vs-V2-400g-report.txt retained separately; new 10000g point uses the common 250-game curve protocol")
            appendLine()
            reports.forEach { appendLine(it) }
        }
        File(directory, "v3-checkpoint-curve-summary.txt").writeText(summary)
        println(summary)
    }
}
