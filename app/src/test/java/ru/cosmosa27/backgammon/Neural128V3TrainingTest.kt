package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** V3 continuation: resume V2 weights and Adam state, then challenge the V2 champion. */
class Neural128V3TrainingTest {
    @Test
    fun trainsV3FromV2AndRuns400GameChampionMatchWhenRequested() {
        val games = System.getProperty("cosmos.neural128.v3.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.v3.games=10000 to run V3", games > 0)

        val sourcePath = System.getProperty("cosmos.neural128.initialSnapshot")
            ?: error("V2 checkpoint path is required")
        val sourceFile = File(sourcePath)
        assertTrue("V2 champion checkpoint is missing: ${sourceFile.absolutePath}", sourceFile.isFile)
        val v2Snapshot = sourceFile.readText().trim()
        assertTrue("Source must be a native V2 checkpoint", v2Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

        val restoredV2 = NeuralValueNetworkV2.deserialize(v2Snapshot)
        assertEquals("V2 checkpoint round-trip must preserve weights and Adam state", v2Snapshot, restoredV2.serialize().trim())

        val seed = System.getProperty("cosmos.neural128.v3.seed")?.toIntOrNull() ?: 20261211
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val training = Neural128Training.train(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = v2Snapshot,
            epsilonStart = 0.05,
            epsilonEnd = 0.02,
            lambda = 0.7
        )

        assertEquals("V3 must resume native V2 weights, not import Orion", false, training.initializedFromOrion)
        assertEquals("Training must confirm native V2 resume", "Resumed native V2 checkpoint", training.initializationDiagnostic)
        assertEquals("All requested V3 self-play games must complete", games, training.completedSelfPlayGames)
        assertTrue("Both colors must contribute balanced trajectories", training.zBalanceValid)

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        for ((game, snapshot) in training.checkpoints) {
            File(directory, "v3_${game}g.txt").writeText(snapshot)
        }
        val v3File = File(directory, "cosmos-narde-mlp-v3-latest.txt")
        v3File.writeText(training.latestSnapshot)

        val trainingReport = buildString {
            appendLine("COSMOS V3 CONTINUED SELF-PLAY TRAINING")
            appendLine("initializedFromV2=true")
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
        File(directory, "neural-128-v3-training-report.txt").writeText(trainingReport)
        println(trainingReport)

        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = training.latestSnapshot,
            championSnapshot = v2Snapshot,
            games = 400,
            seed = 20261211,
            maxTurnsPerGame = maxTurns
        )
        val matchReport = buildString {
            appendLine("V3 CHALLENGER vs V2 CHAMPION")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("v3Wins=${match.candidateWins}")
            appendLine("v2Wins=${match.orionWins}")
            appendLine("winRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("champion=${match.qualifiesAsChampion}")
            appendLine("averageTurns=${match.averageTurns}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("seed=20261211")
        }
        File(directory, "v3-vs-v2-400-game-report.txt").writeText(matchReport)
        println(matchReport)
        assertEquals("All 400 paired V3/V2 games must finish", 400, match.completedGames)
    }
}
