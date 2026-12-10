package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in 100-game paired benchmark against levels 1-5 and neural self-play. */
class PairedTournamentTest {
    @Test
    fun championRuleRequiresWilsonLowerBoundAboveFiftyPercent() {
        assertTrue(PairedTournament.wilsonLowerBound(110, 200) < 0.5)
        assertTrue(PairedTournament.wilsonLowerBound(220, 400) > 0.5)
        assertTrue(PairedTournament.wilsonLowerBound(114, 200) > 0.5)
    }

    @Test
    fun compareOrionTransferV0AgainstOrion128WhenRequested() {
        val games = System.getProperty("cosmos.neural128.v0.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.v0.games=100 to run V0 control", games > 0)
        val orionFile = File("src/main/assets/orion128.txt")
        assertTrue("Frozen Orion128 asset is missing", orionFile.isFile)
        val seed = System.getProperty("cosmos.neural128.v0.seed")?.toIntOrNull() ?: 42
        val maxTurns = System.getProperty("cosmos.neural128.v0.maxTurns")?.toIntOrNull() ?: 700
        val checkpointFile = File("build/neural-training-128/cosmos-narde-mlp-v2-latest.txt")
        assertTrue("Trained V2 checkpoint is required for drift measurement", checkpointFile.isFile)
        val v0Model = NeuralValueNetworkV2.fromOrionSnapshot(orionFile.readText())
        val trainedModel = NeuralValueNetworkV2.deserialize(checkpointFile.readText())
        val drift = trainedModel.driftFrom(v0Model)
        NeuralExpectiminimax.resetDiagnostics()
        val report = PairedTournament.runOrionV0AgainstOrion(orionFile.readText(), games, seed, maxTurns)
        val decisionDiagnostics = NeuralExpectiminimax.diagnostics()
        val pairSplit = PairedTournament.lastPairSplit
        val output = buildString {
            appendLine("ORION TRANSFER V0 vs ORION128 (ZERO TRAINING)")
            appendLine("games=${report.games}")
            appendLine("completed=${report.completedGames}")
            appendLine("candidateWins=${report.candidateWins}")
            appendLine("orionWins=${report.orionWins}")
            appendLine("winRate=${report.winRate}")
            appendLine("wilsonLower95=${report.confidenceLower95}")
            appendLine("averageTurns=${report.averageTurns}")
            appendLine("pairs_1_1=${pairSplit.first}")
            appendLine("pairs_2_0=${pairSplit.second}")
            appendLine("drift_layer1_relative=${drift[0].relativeNorm}")
            appendLine("drift_layer1_cosine=${drift[0].cosineSimilarity}")
            appendLine("drift_layer2_relative=${drift[1].relativeNorm}")
            appendLine("drift_layer2_cosine=${drift[1].cosineSimilarity}")
            appendLine("drift_output_relative=${drift[2].relativeNorm}")
            appendLine("drift_output_cosine=${drift[2].cosineSimilarity}")
            appendLine("decisions=${decisionDiagnostics.decisions}")
            appendLine("near_ties_lt_1e-4=${decisionDiagnostics.nearTies}")
            appendLine("near_tie_rate=${decisionDiagnostics.nearTieRate}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("trainingGames=0")
            appendLine("search=NeuralExpectiminimax-depth-1-both-sides")
        }
        println(output)
        val reportFile = File("build/neural-training-128/orion128-v0-control-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(output)
        assertEquals("All paired V0 control games must finish", games, report.completedGames)
    }

    @Test
    fun compareV2CheckpointAgainstOrion128WhenRequested() {
        val games = System.getProperty("cosmos.neural128.champion.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.champion.games=100 to run the Orion128 match", games > 0)

        val checkpointGames = System.getProperty("cosmos.neural128.champion.checkpoints")
            ?.split(",")
            ?.mapNotNull { it.trim().toIntOrNull() }
            ?.also { require(it.isNotEmpty()) { "No valid checkpoint game numbers supplied" } }
            ?: emptyList()
        val orionCandidates = listOf(
            File("src/main/assets/orion128.txt"),
            File("app/src/main/assets/orion128.txt")
        )
        val orionFile = orionCandidates.firstOrNull { it.isFile }
        assertTrue("Frozen Orion128 asset is missing", orionFile != null)
        val orionSnapshot = orionFile!!.readText()
        val seed = System.getProperty("cosmos.neural128.champion.seed")?.toIntOrNull() ?: 42
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val directory = File("build/neural-training-128")
        directory.mkdirs()
        val summary = StringBuilder()

        val checkpoints = if (checkpointGames.isEmpty()) listOf(0) else checkpointGames
        for (checkpoint in checkpoints) {
            val modelFile = if (checkpoint == 0) {
                File(directory, "cosmos-narde-mlp-v2-latest.txt")
            } else {
                File(directory, "v2_${checkpoint}g.txt")
            }
            assertTrue("V2 checkpoint is missing: ${modelFile.absolutePath}", modelFile.isFile)
            val report = PairedTournament.runAgainstOrion(
                candidateSnapshot = modelFile.readText(),
                orionSnapshot = orionSnapshot,
                games = games,
                seed = seed,
                maxTurnsPerGame = maxTurns
            )
            val label = if (checkpoint == 0) "latest" else "${checkpoint}g"
            val output = buildString {
                appendLine("V2 CANDIDATE vs ORION128")
                appendLine("checkpointGames=$label")
                appendLine("games=${report.games}")
                appendLine("completed=${report.completedGames}")
                appendLine("candidateWins=${report.candidateWins}")
                appendLine("orionWins=${report.orionWins}")
                appendLine("winRate=${report.winRate}")
                appendLine("wilsonLower95=${report.confidenceLower95}")
                appendLine("champion=${report.qualifiesAsChampion}")
                appendLine("averageTurns=${report.averageTurns}")
                appendLine("pairedSeeds=true")
                appendLine("colorSwap=true")
            }
            println(output)
            File(directory, "orion128-champion-$label-report.txt").writeText(output)
            summary.appendLine("checkpointGames=$label,candidateWins=${report.candidateWins},orionWins=${report.orionWins},winRate=${report.winRate},wilsonLower95=${report.confidenceLower95}")
            assertEquals("All paired games must finish for checkpoint $label", games, report.completedGames)
        }
        File(directory, "orion128-checkpoint-tournament-summary.txt").writeText(summary.toString())
    }

    @Test
    fun compareNeuralAgainstLevelsOneAndFiveWhenRequested() {
        val games = System.getProperty("cosmos.neural.tournament.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.tournament.games=100 to run the tournament", games > 0)

        val modelFile = File("build/neural-training/cosmos-narde-mlp.txt")
        assertTrue("Trained model is missing: ${modelFile.absolutePath}", modelFile.isFile)
        val model = modelFile.readText()
        val seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261206
        val maxTurns = System.getProperty("cosmos.neural.tournament.maxTurns")?.toIntOrNull() ?: 700
        val summaries = mutableListOf<String>()

        for (difficulty in listOf(1, 5)) {
            val report = PairedTournament.run(
                modelSnapshot = model,
                games = games,
                seed = seed + difficulty * 100003,
                maxTurnsPerGame = maxTurns,
                opponentDifficulty = difficulty
            )
            assertEquals("All games vs level $difficulty must finish", games, report.completedGames)
            summaries += summary("NEURAL vs LEVEL $difficulty", report)
        }

        val output = summaries.joinToString("\n\n")
        println(output)
        val reportFile = File("build/neural-training/neural-tournament-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(output)
        assertTrue("Tournament report must not be empty", output.isNotBlank())
    }

    private fun summary(label: String, report: PairedTournament.Report): String = buildString {
        appendLine(label)
        appendLine("games=${report.games}")
        appendLine("completed=${report.completedGames}")
        appendLine("neuralSeatWins=${report.neuralWins}")
        appendLine("opponentSeatWins=${report.baselineWins}")
        appendLine("neuralWhiteWins=${report.neuralWhiteWins}")
        appendLine("neuralBlackWins=${report.neuralBlackWins}")
        appendLine("neuralMars=${report.neuralMars}")
        appendLine("neuralHomeMars=${report.neuralHomeMars}")
        appendLine("neuralCox=${report.neuralCox}")
        appendLine("averageTurns=${report.averageTurns}")
        appendLine("colorsSwapped=true")
        appendLine("sameDiceSeedsPerPair=true")
    }
}
