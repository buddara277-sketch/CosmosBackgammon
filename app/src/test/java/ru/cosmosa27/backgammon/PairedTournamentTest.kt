package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Paired comparison of the updated network and the preserved legacy control. */
class PairedTournamentTest {
    @Test
    fun compareUpdatedAndBaselineNetworksAgainstLevelsOneAndFiveWhenRequested() {
        val games = System.getProperty("cosmos.neural.tournament.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.tournament.games=100 to run the tournament", games > 0)

        val modelFile = File("build/neural-training/cosmos-narde-mlp.txt")
        assertTrue("Updated model is missing: ${modelFile.absolutePath}", modelFile.isFile)
        val updatedModel = modelFile.readText()
        val baselineFile = File("build/neural-training/cosmos-narde-mlp-baseline.txt")
        val baselineModel = baselineFile.takeIf { it.isFile }?.readText()
        val seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261208
        val maxTurns = System.getProperty("cosmos.neural.tournament.maxTurns")?.toIntOrNull() ?: 700
        val summaries = mutableListOf<String>()

        for (difficulty in listOf(1, 5)) {
            val updated = PairedTournament.run(
                modelSnapshot = updatedModel,
                games = games,
                seed = seed + difficulty * 100003,
                maxTurnsPerGame = maxTurns,
                opponentDifficulty = difficulty
            )
            assertEquals("All updated-network games vs level $difficulty must finish", games, updated.completedGames)
            summaries += summary("UPDATED NEURAL vs LEVEL $difficulty", updated)

            if (baselineModel != null) {
                val baseline = PairedTournament.run(
                    modelSnapshot = baselineModel,
                    games = games,
                    seed = seed + difficulty * 100003,
                    maxTurnsPerGame = maxTurns,
                    opponentDifficulty = difficulty,
                    legacyControl = true
                )
                assertEquals("All baseline-network games vs level $difficulty must finish", games, baseline.completedGames)
                summaries += summary("LEGACY CONTROL vs LEVEL $difficulty", baseline)
            }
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
