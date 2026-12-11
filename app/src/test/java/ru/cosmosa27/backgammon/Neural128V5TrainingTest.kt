package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** V5 continuation: resume V4 weights and Adam state, then challenge the V4 champion. */
class Neural128V5TrainingTest {
    @Test
    fun trainsV5FromV4AndRuns400GameChampionMatchWhenRequested() {
        val games = System.getProperty("cosmos.neural128.v5.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.v5.games=10000 to run V5", games > 0)

        val sourcePath = System.getProperty("cosmos.neural128.initialSnapshot")
            ?: error("V4 checkpoint path is required")
        val sourceFile = File(sourcePath)
        assertTrue("V4 champion checkpoint is missing: ${sourceFile.absolutePath}", sourceFile.isFile)
        val v4Snapshot = sourceFile.readText().trim()
        assertTrue("Source must be a native neural checkpoint", v4Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

        val restoredV4 = NeuralValueNetworkV2.deserialize(v4Snapshot)
        assertEquals("V4 checkpoint round-trip must preserve weights and Adam state", v4Snapshot, restoredV4.serialize().trim())

        val seed = System.getProperty("cosmos.neural128.v5.seed")?.toIntOrNull() ?: 20261214
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val training = Neural128Training.train(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = v4Snapshot,
            epsilonStart = 0.05,
            epsilonEnd = 0.02,
            lambda = 0.7
        )

        assertEquals("V5 must resume native V4 weights, not import Orion", false, training.initializedFromOrion)
        assertEquals("Training must confirm native checkpoint resume", "Resumed native V2 checkpoint", training.initializationDiagnostic)
        assertEquals("All requested V5 self-play games must complete", games, training.completedSelfPlayGames)
        assertTrue("Both colors must contribute balanced trajectories", training.zBalanceValid)

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        for ((game, snapshot) in training.checkpoints) {
            File(directory, "v5_${game}g.txt").writeText(snapshot)
        }
        val v5File = File(directory, "cosmos-narde-mlp-v5-latest.txt")
        v5File.writeText(training.latestSnapshot)

        val trainingReport = buildString {
            appendLine("COSMOS V5 CONTINUED SELF-PLAY TRAINING")
            appendLine("initializedFromV4=true")
            appendLine("sourceCheckpoint=${sourceFile.name}")
            appendLine("architecture=194-128-128-1")
            appendLine("encoder=nardeai_compatible")
            appendLine("selfPlayGames=${training.completedSelfPlayGames}")
            appendLine("epsilonStart=0.05")
            appendLine("epsilonEnd=0.02")
            appendLine("lambda=0.7")
            appendLine("learningRateBase=0.0005")
            appendLine("replayCapacity=50000")
            appendLine("optimizerUpdates=${NeuralValueNetworkV2.deserialize(training.latestSnapshot).optimizerUpdates}")
            appendLine("whitePositiveRate=${training.whitePositiveRate}")
            appendLine("blackPositiveRate=${training.blackPositiveRate}")
            appendLine("averageTurns=${training.averageTurns}")
            appendLine("initializationDiagnostic=${training.initializationDiagnostic}")
            appendLine()
            append(training.diagnostics)
        }
        File(directory, "neural-128-v5-training-report.txt").writeText(trainingReport)
        println(trainingReport)

        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = training.latestSnapshot,
            championSnapshot = v4Snapshot,
            games = 400,
            seed = 20261214,
            maxTurnsPerGame = maxTurns
        )
        val matchReport = buildString {
            appendLine("V5 CHALLENGER vs V4 CHAMPION")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("v5Wins=${match.candidateWins}")
            appendLine("v4Wins=${match.orionWins}")
            appendLine("winRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("champion=${match.qualifiesAsChampion}")
            appendLine("averageTurns=${match.averageTurns}")
            appendLine("v5WhiteWins=${match.candidateWhiteWins}")
            appendLine("v5BlackWins=${match.candidateBlackWins}")
            appendLine("pairsOneToOne=${match.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("seed=20261214")
            appendLine("maxTurns=$maxTurns")
        }
        File(directory, "v5-vs-v4-400-game-report.txt").writeText(matchReport)
        println(matchReport)
        assertEquals("All 400 paired V5/V4 games must finish", 400, match.completedGames)
    }
}
