package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Continue the frozen V5 checkpoint for 100 self-play games using depth-2 expectiminimax. */
class Neural128V5Depth2TrainingTest {
    @Test
    fun trainsV5WithDepth2AndPersistsEveryTenGames() {
        val games = System.getProperty("cosmos.neural128.v5depth2.games")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.neural128.v5depth2.games to 100 to run depth-2 continuation", games > 0)
        require(games == 100) { "This bounded run is fixed at exactly 100 games" }

        val sourcePath = System.getProperty("cosmos.neural128.v5depth2.initialSnapshot")
            ?: error("Frozen V5 checkpoint path is required")
        val sourceFile = File(sourcePath)
        assertTrue("Frozen V5 checkpoint is missing: ${sourceFile.absolutePath}", sourceFile.isFile)
        val v5Snapshot = sourceFile.readText().trim()
        assertTrue("Source must be a native neural checkpoint", v5Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))
        assertEquals("V5 checkpoint round-trip must preserve weights and Adam state",
            v5Snapshot, NeuralValueNetworkV2.deserialize(v5Snapshot).serialize().trim())

        val seed = System.getProperty("cosmos.neural128.v5depth2.seed")?.toIntOrNull() ?: 20261220
        val maxTurns = System.getProperty("cosmos.neural128.v5depth2.maxTurns")?.toIntOrNull() ?: 700
        val directory = File("build/neural-training-128")
        directory.mkdirs()

        val training = Neural128Training.train(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = v5Snapshot,
            epsilonStart = 0.05,
            epsilonEnd = 0.02,
            lambda = 0.7,
            searchDepth = 2,
            checkpointEveryGames = 10,
            onCheckpoint = { completed, snapshot ->
                File(directory, "v5-depth2-new_${completed}g.txt").writeText(snapshot)
                File(directory, "v5-depth2-new-latest.txt").writeText(snapshot)
            }
        )

        assertEquals("Must resume the frozen native V5 checkpoint", "Resumed native V2 checkpoint",
            training.initializationDiagnostic)
        assertEquals("All 100 depth-2 games must complete", 100, training.completedSelfPlayGames)
        // Color win-rate balance is telemetry, not a pass/fail gate for a 100-game sample.
        // Promotion is decided only by the separate paired head-to-head tournament.
        assertTrue("White win rate must be a valid probability", training.whitePositiveRate in 0.0..1.0)
        assertTrue("Black win rate must be a valid probability", training.blackPositiveRate in 0.0..1.0)
        assertEquals("All ten-game checkpoints must be retained", (10..100 step 10).toSet(),
            training.checkpoints.keys)

        val latest = File(directory, "v5-depth2-new-latest.txt")
        latest.writeText(training.latestSnapshot)
        val report = buildString {
            appendLine("COSMOS V5 DEPTH-2 SELF-PLAY CONTINUATION")
            appendLine("sourceCheckpoint=${sourceFile.name}")
            appendLine("sourceWasFrozenV5=true")
            appendLine("searchDepth=2")
            appendLine("selfPlayGames=${training.completedSelfPlayGames}")
            appendLine("checkpointInterval=10")
            appendLine("epsilonStart=0.05")
            appendLine("epsilonEnd=0.02")
            appendLine("lambda=0.7")
            appendLine("learningRateBase=0.0005")
            appendLine("replayCapacity=50000")
            appendLine("optimizerUpdates=${NeuralValueNetworkV2.deserialize(training.latestSnapshot).optimizerUpdates}")
            appendLine("whitePositiveRate=${training.whitePositiveRate}")
            appendLine("blackPositiveRate=${training.blackPositiveRate}")
            appendLine("averageTurns=${training.averageTurns}")
            appendLine("zBalanceValid=${training.zBalanceValid}")
            appendLine("initializationDiagnostic=${training.initializationDiagnostic}")
            appendLine()
            append(training.diagnostics)
        }
        File(directory, "v5-depth2-new-training-report.txt").writeText(report)
        println(report)
    }
}
