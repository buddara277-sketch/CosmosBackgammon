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
        val checkpointFile = File("build/neural-training-128/cosmos-narde-mlp-v2-latest.txt")\n        assertTrue("Trained V2 checkpoint is required for drift measurement", checkpointFile.isFile)\n        val v0Model = NeuralValueNetworkV2.fromOrionSnapshot(orionFile.readText())\n        val trainedModel = NeuralValueNetworkV2.deserialize(checkpointFile.readText())\n        val drift = trainedModel.driftFrom(v0Model)\n        NeuralExpectiminimax.resetDiagnostics()\n        val report = PairedTournament.runOrionV0AgainstOrion(orionFile.readText(), games, seed, maxTurns)\n        val decisionDiagnostics = NeuralExpectiminimax.diagnostics()\n        val pairSplit = PairedTournament.lastPairSplit
        val output = buildString {
            appendLine("ORION TRANSFER V0 vs ORION128 (ZERO TRAINING)")
            appendLine("games=${report.games}")
            appendLine("completed=${report.completedGames}")
            appendLine("candidateWins=${report.candidateWins}")
            appendLine("orionWins=${report.orionWins}")
            appendLine("winRate=${report.winRate}")
            appendLine("wilsonLower95=${report.confidenceLower95}")
            appendLine("averageTurns=${report.averageTurns}")\n            appendLine("pairs_1_1=${pairSplit.first}")\n            appendLine("pairs_2_0=${pairSplit.second}")\n            appendLine("drift_layer1_relative=${drift[0].relativeNorm}")\n            appendLine("drift_layer1_cosine=${drift[0].cosineSimilarity}")\n            appendLine("drift_layer2_relative=${drift[1].relativeNorm}")\n            appendLine("drift_layer2_cosine=${drift[1].cosineSimilarity}")\n            appendLine("drift_output_relative=${drift[2].relativeNorm}")\n            appendLine("drift_output_cosine=${drift[2].cosineSimilarity}")\n            appendLine("decisions=${decisionDiagnostics.decisions}")\n            appendLine("near_ties_lt_1e-4=${decisionDiagnostics.nearTies}")\n            appendLine("near_tie_rate=${decisionDiagnostics.nearTieRate}")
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

        val modelFile = File("build/neural-training-128/cosmos-narde-mlp-v2-latest.txt")
        assertTrue("V2 checkpoint is missing: ${modelFile.absolutePath}", modelFile.isFile)
        val orionCandidates = listOf(
            File("src/main/assets/orion128.txt"),
            File("app/src/main/assets/orion128.txt")
        )
        val orionFile = orionCandidates.firstOrNull { it.isFile }
        assertTrue("Frozen Orion128 asset is missing", orionFile != null)
        val seed = System.getProperty("cosmos.neural128.champion.seed")?.toIntOrNull() ?: 42
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val report = PairedTournament.runAgainstOrion(
            candidateSnapshot = modelFile.readText(),
            orionSnapshot = orionFile!!.readText(),
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val output = buildString {
            appendLine("V2 CANDIDATE vs ORION128")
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
        val reportFile = File("build/neural-training-128/orion128-champion-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(output)
        assertEquals("All paired games must finish", games, report.completedGames)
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

        val output = summaries.joinToString("\\n\\n")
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
