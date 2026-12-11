package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** V6 continuation: resume V5 weights and Adam state, then challenge the V5 champion. */
class Neural128V6TrainingTest {
    @Test
    fun trainsV6FromV5AndRuns400GameChampionMatchWhenRequested() {
        val games = System.getProperty("cosmos.neural128.v6.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.v6.games=10000 to run V6", games > 0)

        val sourcePath = System.getProperty("cosmos.neural128.initialSnapshot")
            ?: error("V5 checkpoint path is required")
        val sourceFile = File(sourcePath)
        assertTrue("V5 champion checkpoint is missing: ${sourceFile.absolutePath}", sourceFile.isFile)
        val v5Snapshot = sourceFile.readText().trim()
        assertTrue("Source must be a native neural checkpoint", v5Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

        val restoredV5 = NeuralValueNetworkV2.deserialize(v5Snapshot)
        assertEquals("V5 checkpoint round-trip must preserve weights and Adam state", v5Snapshot, restoredV5.serialize().trim())

        val seed = System.getProperty("cosmos.neural128.v6.seed")?.toIntOrNull() ?: 20261215
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val training = Neural128Training.train(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = v5Snapshot,
            epsilonStart = 0.05,
            epsilonEnd = 0.02,
            lambda = 0.7
        )

        assertEquals("V6 must resume native V5 weights, not import Orion", false, training.initializedFromOrion)
        assertEquals("Training must confirm native checkpoint resume", "Resumed native V2 checkpoint", training.initializationDiagnostic)
        assertEquals("All requested V6 self-play games must complete", games, training.completedSelfPlayGames)
        assertTrue("Both colors must contribute balanced trajectories", training.zBalanceValid)

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        for ((game, snapshot) in training.checkpoints) {
            File(directory, "v6_${game}g.txt").writeText(snapshot)
        }
        val v6File = File(directory, "cosmos-narde-mlp-v6-latest.txt")
        v6File.writeText(training.latestSnapshot)

        val trainingReport = buildString {
            appendLine("COSMOS V6 CONTINUED SELF-PLAY TRAINING")
            appendLine("initializedFromV5=true")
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
        File(directory, "neural-128-v6-training-report.txt").writeText(trainingReport)
        println(trainingReport)

        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = training.latestSnapshot,
            championSnapshot = v5Snapshot,
            games = 400,
            seed = 20261215,
            maxTurnsPerGame = maxTurns
        )
        val matchReport = buildString {
            appendLine("V6 CHALLENGER vs V5 CHAMPION")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("v6Wins=${match.candidateWins}")
            appendLine("v5Wins=${match.orionWins}")
            appendLine("winRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("champion=${match.qualifiesAsChampion}")
            appendLine("averageTurns=${match.averageTurns}")
            appendLine("v6WhiteWins=${match.candidateWhiteWins}")
            appendLine("v6BlackWins=${match.candidateBlackWins}")
            appendLine("pairsOneToOne=${match.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("seed=20261215")
            appendLine("maxTurns=$maxTurns")
        }
        File(directory, "v6-vs-v5-400-game-report.txt").writeText(matchReport)
        println(matchReport)
        assertEquals("All 400 paired V6/V5 games must finish", 400, match.completedGames)
    }
}
