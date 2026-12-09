package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Evaluates the independently trained 64- and 128-unit students against the
 * same level-5 baseline using paired seeds and swapped colors.
 */
class NardeAiStudentPairTournamentTest {
    @Test
    fun compareBothStudentsAgainstLevelFiveWhenRequested() {
        val games = System.getProperty("cosmos.nardeai.student.tournament.games")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.nardeai.student.tournament.games to run the pair benchmark", games > 0)

        val directory = File("build/nardeai-student-models")
        val model64 = File(directory, "cosmos-narde-mlp-64.txt")
        val model128 = File(directory, "cosmos-narde-mlp-128.txt")
        assertTrue("Cosmos64 checkpoint is missing: ${model64.absolutePath}", model64.isFile)
        assertTrue("Cosmos128 checkpoint is missing: ${model128.absolutePath}", model128.isFile)

        val seed = System.getProperty("cosmos.nardeai.student.tournament.seed")?.toIntOrNull() ?: 20261210
        val maxTurns = System.getProperty("cosmos.nardeai.student.tournament.maxTurns")?.toIntOrNull() ?: 700
        val reports = listOf(
            "COSMOS 64 vs LEVEL 5" to model64,
            "COSMOS 128 vs LEVEL 5" to model128
        ).map { (label, file) ->
            val report = PairedTournament.run(
                modelSnapshot = file.readText(),
                games = games,
                seed = seed,
                maxTurnsPerGame = maxTurns,
                opponentDifficulty = 5
            )
            assertEquals("All paired games must finish for $label", games, report.completedGames)
            label to report
        }

        val output = buildString {
            for ((label, report) in reports) {
                appendLine(label)
                appendLine("games=${report.games}")
                appendLine("completed=${report.completedGames}")
                appendLine("modelWins=${report.neuralWins}")
                appendLine("level5Wins=${report.baselineWins}")
                appendLine("modelWhiteWins=${report.neuralWhiteWins}")
                appendLine("modelBlackWins=${report.neuralBlackWins}")
                appendLine("modelMars=${report.neuralMars}")
                appendLine("modelHomeMars=${report.neuralHomeMars}")
                appendLine("modelCox=${report.neuralCox}")
                appendLine("averageTurns=${report.averageTurns}")
                appendLine("colorsSwapped=true")
                appendLine("sameDiceSeedsPerPair=true")
                appendLine()
            }
        }
        val reportFile = File(directory, "student-pair-tournament-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(output)
        println(output)
        assertTrue("Pair tournament report must not be empty", reportFile.length() > 0)
    }
}
